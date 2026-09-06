"""TASK 27 -- free extractions from existing data. Read-only.

No GPU, no model loading, no pipeline runs, no re-scoring. Reuses the exact
statistical machinery of scripts/eval/paired_stats.py (commit 015b42d,
unmodified): exact Wilcoxon signed-rank (two-sided), exact binomial sign
test, bootstrap 95% CI (10,000 resamples, seed 42, percentile), paired
Cohen's d.

  A. cond4-cond3 and cond3-cond2 paired tests (EN, clip_intent + clip_self),
     from results/eval/metrics/20260901-105021/scores_corrected.csv
  B. kept_token_fraction distribution over the 20 EN cond-3 runs +
     its correlation with clip_intent, from
     results/eval/metrics/20260901-105021/geom_corr_task15.json (c3_rows)
  C. closed-vocabulary binding check over held-out cond-4 (both languages),
     from results/eval/final_ablation_sweep/20260831-095548/summary.json

Output: results/eval/paired_stats_ext/<ts>/{stats.csv, figures.json, report.md}

    envs/eval_metrics/bin/python scripts/eval/paired_stats_ext.py
"""

import csv
import datetime as _dt
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "eval"))
import final_ablation_sweep as S          # noqa: E402  EN_PROMPTS
import paired_stats as PS                 # noqa: E402  (unchanged; commit 015b42d)

SCORES = os.path.join(ROOT, "results", "eval", "metrics", "20260901-105021",
                      "scores_corrected.csv")
GEOM = os.path.join(ROOT, "results", "eval", "metrics", "20260901-105021",
                    "geom_corr_task15.json")
SWEEP_SUMMARY = os.path.join(ROOT, "results", "eval", "final_ablation_sweep",
                             "20260831-095548", "summary.json")
OUT_ROOT = os.path.join(ROOT, "results", "eval", "paired_stats_ext")

KNOWN_OBJECTS = [
    "wall clock", "tape measure", "candle holder",
    "vase", "chair", "clock", "mug", "teapot", "horse",
    "table", "sofa", "bed", "plate", "bowl", "wrench", "screwdriver",
]


def _commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"],
                                       cwd=ROOT, text=True).strip()
    except Exception:
        return None


def _load_week6_en():
    rows = list(csv.DictReader(open(SCORES)))
    idx = {p: i + 1 for i, p in enumerate(S.EN_PROMPTS)}
    out = {}
    for r in rows:
        if r["group"] != "EN":
            continue
        out[(idx[r["prompt"]], int(r["condition"]))] = {
            "clip_intent": float(r["clip_intent"]),
            "clip_selfconsistency": float(r["clip_selfconsistency"]),
        }
    return out


# --------------------------------------------------------------------------
def part_a(w6):
    rows = []
    specs = [
        ("A1 cond4-minus-cond3", 4, 3, list(range(1, 21))),
        ("A2 cond3-minus-cond2", 3, 2, [i for i in range(1, 21) if (i, 2) in w6]),
    ]
    for label, ka, kb, items in specs:
        dropped = [i for i in range(1, 21) if i not in items]
        for metric in ("clip_intent", "clip_selfconsistency"):
            a = [w6[(i, ka)][metric] for i in items]
            b = [w6[(i, kb)][metric] for i in items]
            r = PS._paired_row(label, metric,
                               f"EN_pairwise_complete_n{len(items)}", a, b)
            r["dropped_items"] = ";".join(f"item{i}" for i in dropped) or "none"
            rows.append(r)
    return rows


# --------------------------------------------------------------------------
def part_b():
    d = json.load(open(GEOM))
    c3 = sorted(d["c3_rows"], key=lambda r: r["item"])
    assert len(c3) == 20
    ktf = np.array([r["kept_token_fraction"] for r in c3], float)
    clip = np.array([r["clip_intent"] for r in c3], float)
    kept = [r["kept_tokens"] for r in c3]
    dropd = [r["dropped_tokens"] for r in c3]
    total = [k + dr for k, dr in zip(kept, dropd)]

    q = np.percentile(ktf, [0, 25, 50, 75, 100])
    pr = PS.pearson_r(ktf, clip)
    sr = PS.spearman_r(ktf, clip)
    pr_lo, pr_hi = PS.boot_ci_r(ktf, clip, "pearson")
    sr_lo, sr_hi = PS.boot_ci_r(ktf, clip, "spearman")

    cited = d["pearson_within_cond3"]["clip_intent~kept_token_fraction"]

    return {
        "source_file": os.path.relpath(GEOM, ROOT),
        "source_field": "c3_rows[*].kept_token_fraction  (= kept_tokens / (kept_tokens+dropped_tokens))",
        "value_type": ("derived count fraction: (# DINO patch tokens with foreground "
                       "area-fraction > threshold 0.1, + always-kept CLS) / 1025 total "
                       "tokens. NOT the continuous per-patch foreground fraction."),
        "n": 20, "condition": 3, "group": "EN",
        "total_tokens_per_run": sorted(set(total)),
        "per_item": [{"item": r["item"], "kept_tokens": r["kept_tokens"],
                      "dropped_tokens": r["dropped_tokens"],
                      "kept_token_fraction": r["kept_token_fraction"],
                      "clip_intent_cond3": r["clip_intent"]} for r in c3],
        "distribution": {
            "min": round(float(q[0]), 6), "p25": round(float(q[1]), 6),
            "median": round(float(q[2]), 6), "p75": round(float(q[3]), 6),
            "max": round(float(q[4]), 6),
            "mean": round(float(ktf.mean()), 6),
            "sd_ddof1": round(float(ktf.std(ddof=1)), 6),
            "percentile_method": "numpy.percentile default (linear interpolation)",
        },
        "corr_kept_token_fraction_vs_clip_intent_cond3": {
            "n": 20, "condition": 3,
            "pearson_r": round(pr, 6),
            "pearson_boot95": [round(pr_lo, 6), round(pr_hi, 6)],
            "spearman_r": round(sr, 6),
            "spearman_boot95": [round(sr_lo, 6), round(sr_hi, 6)],
            "cited_in_CLAUDE_md": "r ~= +0.673",
            "cited_value_in_file_pearson_within_cond3": cited,
            "reproduces_exactly": bool(round(pr, 4) == round(cited, 4)),
            "reproduce_note": (f"file stores {cited} (rounded 4dp); recomputed Pearson "
                               f"{round(pr, 4)}; n=20, condition 3, EN group."),
        },
    }


# --------------------------------------------------------------------------
def part_c():
    d = json.load(open(SWEEP_SUMMARY))
    pi = {(r["lang"], r["item"]): r for r in d["cond4_classification"]["per_item"]}
    rows = {(r["lang"], r["item"]): r for r in d["rows"] if r["cond"] == 4}

    unknown = []
    rejected_not_unknown = []
    for k in sorted(rows):
        rw = rows[k]
        p = pi[k]
        assert rw["identity_status"] == p["identity_status"]
        if rw["identity_status"] == "unknown":
            unknown.append({
                "lang": k[0], "item": k[1],
                "parsed_input_string": p.get("proxy", ""),
                "final": rw["final"],
                "classification": p["classification"],
            })
        elif rw["final"] != "accept":
            rejected_not_unknown.append({
                "lang": k[0], "item": k[1],
                "identity_status": rw["identity_status"],
                "final": rw["final"],
                "classification": p["classification"],
                "parsed_input_string": p.get("proxy", ""),
            })

    en_gt = {r["item"]: r["gt_object"] for r in d["cond4_classification"]["per_item"]
             if r["lang"] == "en"}
    from collections import Counter
    fam_counts = Counter(en_gt.values())
    never = [f for f in KNOWN_OBJECTS if f not in fam_counts]

    return {
        "source_file": os.path.relpath(SWEEP_SUMMARY, ROOT),
        "cond4_runs": {"EN": 20, "FA": 20, "total": 40},
        "identity_status_unknown": {
            "count": len(unknown),
            "count_EN": sum(1 for u in unknown if u["lang"] == "en"),
            "count_FA": sum(1 for u in unknown if u["lang"] == "fa"),
            "runs": unknown,
        },
        "rejected_with_identity_status_NOT_unknown": {
            "count": len(rejected_not_unknown),
            "count_EN": sum(1 for u in rejected_not_unknown if u["lang"] == "en"),
            "count_FA": sum(1 for u in rejected_not_unknown if u["lang"] == "fa"),
            "runs": rejected_not_unknown,
        },
        "known_objects_16": KNOWN_OBJECTS,
        "families_exercised_by_20_EN_heldout_prompts": {
            "exercised": sorted(fam_counts),
            "counts": dict(fam_counts),
            "never_used": never,
        },
        "note": ("identity_status is byte-identical between summary.json 'rows' "
                 "(cond==4) and cond4_classification.per_item for all 40 runs."),
    }


# --------------------------------------------------------------------------
def main():
    w6 = _load_week6_en()
    a_rows = part_a(w6)
    b = part_b()
    c = part_c()

    ts = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = os.path.join(OUT_ROOT, ts)
    os.makedirs(out_dir, exist_ok=True)

    cols = ["comparison", "metric", "subset", "n_pairs", "dropped_items",
            "mean_treatment", "mean_baseline", "mean_diff", "sd_diff",
            "cohens_d_paired", "n_improve", "n_worsen", "n_tie",
            "wilcoxon_W", "wilcoxon_Wplus", "wilcoxon_Wminus",
            "wilcoxon_p_exact", "wilcoxon_p_normal",
            "signtest_p_exact", "signtest_pos_neg",
            "boot_ci_lo", "boot_ci_hi", "boot_resamples", "boot_seed",
            "sig_0.05_wilcoxon_exact"]
    with open(os.path.join(out_dir, "stats.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in a_rows:
            w.writerow(r)

    json.dump({"part_B_kept_token_fraction": b, "part_C_closed_vocab": c},
              open(os.path.join(out_dir, "figures.json"), "w"),
              ensure_ascii=False, indent=2)

    meta = {
        "task": "TASK 27 -- free extractions (read-only)",
        "generated": _dt.datetime.now().isoformat(timespec="seconds"),
        "commit": _commit(),
        "reuses": "scripts/eval/paired_stats.py (commit 015b42d, unmodified)",
        "inputs": {"A": SCORES, "B": GEOM, "C": SWEEP_SUMMARY},
        "bootstrap": {"resamples": PS.BOOT_N, "seed": PS.BOOT_SEED,
                      "method": "percentile 2.5/97.5, rng re-seeded per cell"},
        "alpha": 0.05, "headline_test": "Wilcoxon signed-rank exact (two-sided)",
    }
    json.dump(meta, open(os.path.join(out_dir, "meta.json"), "w"), indent=2)

    _md(out_dir, a_rows, b, c, meta)
    print(f"[paired_stats_ext] wrote {out_dir}/{{stats.csv,figures.json,meta.json,report.md}}")
    _console(a_rows, b, c)


def _md(out_dir, a_rows, b, c, meta):
    L = ["# TASK 27 -- free extractions", "",
         f"commit `{meta['commit']}` · reuses paired_stats.py (015b42d) · "
         "Wilcoxon exact two-sided, alpha=0.05, bootstrap 10k seed 42.", ""]
    L += ["## Part A -- paired tests (EN, scores_corrected.csv)", "",
          "| comparison | metric | n | dropped | mean Δ | sd Δ | Cohen d | +/-/tie | "
          "Wilcoxon W | p exact | p normal | sign p | boot 95% CI | sig@.05 |",
          "|---|---|--:|--|--:|--:|--:|--:|--:|--:|--:|--:|--|--|"]
    for r in a_rows:
        L.append(
            f"| {r['comparison']} | {r['metric']} | {r['n_pairs']} | {r['dropped_items']} | "
            f"{r['mean_diff']:+.4f} | {r['sd_diff']:.4f} | {r['cohens_d_paired']:+.3f} | "
            f"{r['n_improve']}/{r['n_worsen']}/{r['n_tie']} | {r['wilcoxon_W']:.1f} | "
            f"{r['wilcoxon_p_exact']:.4f} | {r['wilcoxon_p_normal']:.4f} | "
            f"{r['signtest_p_exact']:.4f} | [{r['boot_ci_lo']:+.4f}, {r['boot_ci_hi']:+.4f}] | "
            f"{'YES' if r['sig_0.05_wilcoxon_exact'] is True else 'no'} |")
    d = b["distribution"]
    L += ["", "## Part B -- kept_token_fraction (20 EN cond-3 runs)", "",
          f"Source: `{b['source_file']}` field `c3_rows[*].kept_token_fraction`. "
          f"Value type: {b['value_type']}", "",
          f"min {d['min']:.4f} · p25 {d['p25']:.4f} · median {d['median']:.4f} · "
          f"p75 {d['p75']:.4f} · max {d['max']:.4f} · mean {d['mean']:.4f} · "
          f"sd(ddof1) {d['sd_ddof1']:.4f}", "",
          "| item | kept_tokens | dropped | kept_token_fraction | clip_intent (cond3) |",
          "|--:|--:|--:|--:|--:|"]
    for r in b["per_item"]:
        L.append(f"| {r['item']} | {r['kept_tokens']} | {r['dropped_tokens']} | "
                 f"{r['kept_token_fraction']:.4f} | {r['clip_intent_cond3']:.4f} |")
    cc = b["corr_kept_token_fraction_vs_clip_intent_cond3"]
    L += ["", f"Pearson r = {cc['pearson_r']:+.4f}  boot95 [{cc['pearson_boot95'][0]:+.4f}, "
          f"{cc['pearson_boot95'][1]:+.4f}]  (n={cc['n']}, cond {cc['condition']})",
          f"Spearman r = {cc['spearman_r']:+.4f}  boot95 [{cc['spearman_boot95'][0]:+.4f}, "
          f"{cc['spearman_boot95'][1]:+.4f}]",
          f"CLAUDE.md cites {cc['cited_in_CLAUDE_md']}; file field "
          f"`pearson_within_cond3` = {cc['cited_value_in_file_pearson_within_cond3']}; "
          f"reproduces_exactly = {cc['reproduces_exactly']}. {cc['reproduce_note']}"]

    u = c["identity_status_unknown"]
    rn = c["rejected_with_identity_status_NOT_unknown"]
    fam = c["families_exercised_by_20_EN_heldout_prompts"]
    L += ["", "## Part C -- closed-vocabulary binding check (held-out cond-4)", "",
          f"identity_status == 'unknown': **{u['count']}** "
          f"(EN {u['count_EN']}, FA {u['count_FA']})", ""]
    if u["runs"]:
        L += ["| lang | item | parsed input string | final |", "|---|--:|---|---|"]
        for r in u["runs"]:
            L.append(f"| {r['lang']} | {r['item']} | {r['parsed_input_string']!r} | {r['final']} |")
    L += ["", f"rejected with identity_status != 'unknown': **{rn['count']}** "
          f"(EN {rn['count_EN']}, FA {rn['count_FA']})", "",
          "| lang | item | identity_status | classification |", "|---|--:|---|---|"]
    for r in rn["runs"]:
        L.append(f"| {r['lang']} | {r['item']} | {r['identity_status']} | {r['classification']} |")
    L += ["", f"KNOWN_OBJECTS (16): {', '.join(c['known_objects_16'])}", "",
          f"Families exercised by the 20 EN held-out prompts: {len(fam['exercised'])}/16 -- "
          f"counts {fam['counts']}", "",
          f"Families never used: {fam['never_used'] if fam['never_used'] else 'none'}"]
    open(os.path.join(out_dir, "report.md"), "w").write("\n".join(L))


def _console(a_rows, b, c):
    print("\n=== PART A ===")
    for r in a_rows:
        print(f"{r['comparison']:22} {r['metric']:20} n={r['n_pairs']:2} drop={r['dropped_items']:8} "
              f"diff={r['mean_diff']:+.4f} sd={r['sd_diff']:.4f} d={r['cohens_d_paired']:+.3f} "
              f"+/-/=:{r['n_improve']}/{r['n_worsen']}/{r['n_tie']} W={r['wilcoxon_W']:.1f} "
              f"p_exact={r['wilcoxon_p_exact']:.4f} sign_p={r['signtest_p_exact']:.4f} "
              f"CI=[{r['boot_ci_lo']:+.4f},{r['boot_ci_hi']:+.4f}] sig={r['sig_0.05_wilcoxon_exact']}")
    d = b["distribution"]
    print("\n=== PART B ===")
    print(f"kept_token_fraction  min={d['min']:.4f} p25={d['p25']:.4f} median={d['median']:.4f} "
          f"p75={d['p75']:.4f} max={d['max']:.4f} mean={d['mean']:.4f} sd={d['sd_ddof1']:.4f}")
    print("per-item:", [f"{r['item']}:{r['kept_token_fraction']:.4f}" for r in b["per_item"]])
    cc = b["corr_kept_token_fraction_vs_clip_intent_cond3"]
    print(f"Pearson r={cc['pearson_r']:+.4f} CI{cc['pearson_boot95']}  "
          f"Spearman r={cc['spearman_r']:+.4f} CI{cc['spearman_boot95']}  "
          f"(file cites {cc['cited_value_in_file_pearson_within_cond3']}, exact={cc['reproduces_exactly']})")
    print("\n=== PART C ===")
    u = c["identity_status_unknown"]
    print(f"identity_status=='unknown': {u['count']} (EN {u['count_EN']}, FA {u['count_FA']})")
    for r in u["runs"]:
        print(f"   {r['lang']} item {r['item']:>2}: {r['parsed_input_string']!r}  -> {r['final']}")
    rn = c["rejected_with_identity_status_NOT_unknown"]
    print(f"rejected, identity_status != 'unknown': {rn['count']} (EN {rn['count_EN']}, FA {rn['count_FA']})")
    for r in rn["runs"]:
        print(f"   {r['lang']} item {r['item']:>2}: id={r['identity_status']}  {r['classification']}")
    fam = c["families_exercised_by_20_EN_heldout_prompts"]
    print(f"families exercised: {len(fam['exercised'])}/16   never used: {fam['never_used'] or 'none'}")


if __name__ == "__main__":
    main()

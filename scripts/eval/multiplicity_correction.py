"""Task 31 Part B -- multiplicity correction (supervisor item E2).

Sensitivity analysis only -- does NOT replace or move any pre-committed
adoption criterion. Pure arithmetic (Holm-Bonferroni, plain Bonferroni) on
p-values that already exist on disk, read verbatim from:
  - results/eval/paired_stats/20260906-191018/stats.csv      (B1 Hunyuan rows,
    B2 cond-vs-cond1 clip_intent rows)
  - results/eval/paired_stats_ext/20260906-201245/stats.csv  (A1 cond4-3, A2
    cond3-2, both clip_intent and clip_selfconsistency)
No re-testing, no GPU, no pipeline change.

Three comparisons (cond2-1, cond3-1, cond4-1) were never previously assembled
for clip_selfconsistency in either prior script (only clip_intent was run for
those in paired_stats.py's B2). Those three, and ONLY those three, are
computed fresh here -- via paired_stats.py's own unmodified `_paired_row` /
`wilcoxon_signed_rank` functions over the same already-existing
scores_corrected.csv columns (no new experiment, no new render, no new
score -- clip_selfconsistency was already computed and sitting in that CSV
for every condition; it just was not yet paired-tested for these three
comparisons). This is flagged explicitly per-row in the output ("freshly_
computed": true) so it is never mistaken for a previously-reported number.

Families (defined explicitly, per the task's instruction to state the
definition used):
  FAMILY 1 -- clip_intent, 5 ablation comparisons: cond2-cond1, cond3-cond1,
              cond4-cond1, cond3-cond2, cond4-cond3 (EN, held-out sweep).
  FAMILY 2 -- the same 5 comparisons, clip_selfconsistency metric.
  FAMILY 3 -- the Hunyuan-vs-TripoSR neutral-render benchmark comparisons:
              {clip_full, clip_object, imagereward_full, imagereward_object}
              x {all 20 items, the frozen 17-item subset excluding {2,13,14}}
              = 8 comparisons. (clip_* are the pre-committed PRIMARY metric,
              imagereward_* SECONDARY -- per Task 22's F1; both metrics'
              comparisons are included in this family since multiplicity
              correction should account for every comparison actually
              examined, not only the primary ones.)

    envs/eval_metrics/bin/python scripts/eval/multiplicity_correction.py
"""

import csv
import datetime as _dt
import json
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "eval"))
import paired_stats as PS  # noqa: E402  (unchanged; reused verbatim)

STATS_B = os.path.join(ROOT, "results", "eval", "paired_stats", "20260906-191018", "stats.csv")
STATS_EXT = os.path.join(ROOT, "results", "eval", "paired_stats_ext", "20260906-201245", "stats.csv")
OUT_ROOT = os.path.join(ROOT, "results", "eval", "multiplicity_correction")
ALPHA = 0.05


def _commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return None


def _read_p(path, comparison, metric, subset=None):
    for r in csv.DictReader(open(path)):
        if r.get("comparison") != comparison or r.get("metric") != metric:
            continue
        if subset is not None and r.get("subset") != subset:
            continue
        return dict(comparison=comparison, metric=metric, subset=r.get("subset"),
                    n_pairs=r.get("n_pairs"), mean_diff=r.get("mean_diff"),
                    p_exact=float(r["wilcoxon_p_exact"]), source=os.path.relpath(path, ROOT),
                    freshly_computed=False)
    raise KeyError(f"not found: {comparison} / {metric} / {subset} in {path}")


def holm_bonferroni_adjust(pvals):
    """Standard step-down Holm-Bonferroni. Returns adjusted p-values aligned
    to the INPUT order (enforced monotone non-decreasing along the sorted
    sequence, each also floored by all smaller-p adjustments, capped at 1)."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        k = rank + 1
        val = (m - k + 1) * pvals[idx]
        running_max = max(running_max, val)
        adj[idx] = min(1.0, running_max)
    return adj


def bonferroni_adjust(pvals):
    m = len(pvals)
    return [min(1.0, p * m) for p in pvals]


def compute_fresh_selfconsistency_cond_vs_cond1():
    """The only NEW statistical computation in this script: cond{2,3,4}-vs-
    cond1 on clip_selfconsistency, EN, exactly mirroring paired_stats.py's
    existing B2 loop (same pairwise-completeness rule, same _paired_row),
    just for the metric B2 did not originally run."""
    W6 = PS._load_week6_en()
    items_all = list(range(1, 21))
    rows = {}
    for k in (2, 3, 4):
        pairs = [(i, W6[(i, k)]["clip_selfconsistency"], W6[(i, 1)]["clip_selfconsistency"])
                 for i in items_all if (i, k) in W6 and (i, 1) in W6]
        its = [p[0] for p in pairs]
        ck = [p[1] for p in pairs]
        c1 = [p[2] for p in pairs]
        r = PS._paired_row(f"B2 cond{k}-minus-cond1", "clip_selfconsistency",
                           f"EN_pairwise_complete_n{len(pairs)}", ck, c1)
        rows[k] = dict(comparison=f"cond{k}-minus-cond1", metric="clip_selfconsistency",
                       subset=r["subset"], n_pairs=r["n_pairs"], mean_diff=r["mean_diff"],
                       p_exact=r["wilcoxon_p_exact"], source="freshly computed (this script) "
                       "via paired_stats._paired_row, unmodified, over scores_corrected.csv's "
                       "existing clip_selfconsistency column", freshly_computed=True)
    return rows


def main():
    # ---- FAMILY 1: clip_intent, 5 ablation comparisons ----
    fam1 = [
        _read_p(STATS_B, "B2 cond2-minus-cond1", "clip_intent"),
        _read_p(STATS_B, "B2 cond3-minus-cond1", "clip_intent"),
        _read_p(STATS_B, "B2 cond4-minus-cond1", "clip_intent"),
        _read_p(STATS_EXT, "A2 cond3-minus-cond2", "clip_intent"),
        _read_p(STATS_EXT, "A1 cond4-minus-cond3", "clip_intent"),
    ]
    for r in fam1:
        r["comparison"] = r["comparison"].split(" ", 1)[1].replace("-minus-", "-")

    # ---- FAMILY 2: clip_selfconsistency, same 5 comparisons ----
    fresh = compute_fresh_selfconsistency_cond_vs_cond1()
    ext32 = _read_p(STATS_EXT, "A2 cond3-minus-cond2", "clip_selfconsistency")
    ext43 = _read_p(STATS_EXT, "A1 cond4-minus-cond3", "clip_selfconsistency")
    ext32["comparison"] = "cond3-cond2"
    ext43["comparison"] = "cond4-cond3"
    fam2 = [
        dict(fresh[2], comparison="cond2-cond1"),
        dict(fresh[3], comparison="cond3-cond1"),
        dict(fresh[4], comparison="cond4-cond1"),
        ext32,
        ext43,
    ]

    # ---- FAMILY 3: Hunyuan-vs-TripoSR neutral benchmark, 8 comparisons ----
    fam3 = []
    for metric in ("clip_full", "clip_object", "imagereward_full", "imagereward_object"):
        for subset in ("all20", "subset17_excl_2_13_14"):
            r = _read_p(STATS_B, "B1 Hunyuan-minus-TripoSR", metric, subset)
            r["comparison"] = f"Hunyuan-TripoSR [{subset}]"
            fam3.append(r)

    families = {"family1_clip_intent": fam1, "family2_clip_selfconsistency": fam2,
               "family3_hunyuan_benchmark": fam3}

    for fam_rows in families.values():
        pvals = [r["p_exact"] for r in fam_rows]
        holm = holm_bonferroni_adjust(pvals)
        bonf = bonferroni_adjust(pvals)
        for r, h, b in zip(fam_rows, holm, bonf):
            r["p_holm"] = round(h, 6)
            r["p_bonferroni"] = round(b, 6)
            r["survives_holm_0.05"] = bool(h < ALPHA)
            r["survives_bonferroni_0.05"] = bool(b < ALPHA)
            r["survives_uncorrected_0.05"] = bool(r["p_exact"] < ALPHA)

    ts = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = os.path.join(OUT_ROOT, ts)
    os.makedirs(out_dir, exist_ok=True)

    meta = dict(
        task="Task 31 Part B -- multiplicity correction (sensitivity analysis, not a "
             "replacement for pre-committed adoption criteria)",
        generated=_dt.datetime.now().isoformat(timespec="seconds"),
        commit=_commit(),
        alpha=ALPHA,
        family_definitions={
            "family1_clip_intent": "5 EN clip_intent ablation comparisons: cond2-cond1, "
                                    "cond3-cond1, cond4-cond1, cond3-cond2, cond4-cond3",
            "family2_clip_selfconsistency": "the same 5 comparisons, clip_selfconsistency metric "
                                             "(cond2-1/3-1/4-1 freshly computed for this family; "
                                             "see freshly_computed flag per row)",
            "family3_hunyuan_benchmark": "Hunyuan-vs-TripoSR neutral-render comparisons: "
                                         "{clip_full, clip_object, imagereward_full, "
                                         "imagereward_object} x {all 20 items, 17-item subset "
                                         "excl. degenerate {2,13,14}} = 8 comparisons",
        },
        methods={
            "holm_bonferroni": "step-down: sort ascending, adjusted p_(k) = max_{j<=k} "
                               "(m-j+1)*p_(j), monotone-enforced, capped at 1.0",
            "bonferroni": "p_adj = min(1, m * p_raw)",
        },
        sources=[os.path.relpath(STATS_B, ROOT), os.path.relpath(STATS_EXT, ROOT)],
        note="This is a sensitivity analysis only. The pre-committed criteria "
             "(Task 22 F1-F5, the Week-6 adoption rules, Task 9's translation-fidelity "
             "adoption rule) are NOT altered by anything in this file.",
    )
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    with open(os.path.join(out_dir, "families.json"), "w") as f:
        json.dump(families, f, indent=2)

    cols = ["comparison", "metric", "subset", "n_pairs", "mean_diff", "p_exact",
            "p_holm", "p_bonferroni", "survives_uncorrected_0.05",
            "survives_holm_0.05", "survives_bonferroni_0.05", "freshly_computed", "source"]
    with open(os.path.join(out_dir, "adjusted_pvalues.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for fam_name, rows in families.items():
            for r in rows:
                row = {c: r.get(c, "") for c in cols}
                w.writerow(row)

    print(f"[multiplicity_correction] alpha={ALPHA}\n")
    for fam_name, rows in families.items():
        print(f"=== {fam_name} (m={len(rows)}) ===")
        print(f"{'comparison':24}{'metric':22}{'subset':26}{'n':>4}  {'p_raw':>9}  "
              f"{'p_holm':>9}  {'p_bonf':>9}  raw/holm/bonf survive")
        for r in rows:
            surv = f"{'Y' if r['survives_uncorrected_0.05'] else 'n'}/" \
                   f"{'Y' if r['survives_holm_0.05'] else 'n'}/" \
                   f"{'Y' if r['survives_bonferroni_0.05'] else 'n'}"
            fresh_tag = " [FRESH]" if r.get("freshly_computed") else ""
            print(f"{r['comparison']:24}{r['metric']:22}{str(r['subset']):26}"
                  f"{str(r['n_pairs']):>4}  {r['p_exact']:>9.6f}  {r['p_holm']:>9.6f}  "
                  f"{r['p_bonferroni']:>9.6f}  {surv}{fresh_tag}")
        print()
    print(f"[multiplicity_correction] wrote {out_dir}/{{meta.json,families.json,adjusted_pvalues.csv}}")


if __name__ == "__main__":
    main()

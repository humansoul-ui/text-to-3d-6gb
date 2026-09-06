"""TASK 26 Part B -- paired statistics over EXISTING result CSVs.

Read-only. No model loading, no rendering, no scoring, no GPU. Does NOT modify
or import compute_metrics.py / aggregate_metrics.py / score_neutral_renders.py.

scipy is NOT installed in envs/eval_metrics, so the Wilcoxon signed-rank test
(exact, via DP over the null sign-permutation distribution + a normal-approx
cross-check), the exact sign test, the bootstrap CIs and Cohen's d are all
implemented here in numpy. Pearson r = numpy corrcoef; Spearman r = Pearson on
average ranks.

Inputs:
  results/eval/neutral_scores/20260903-181726/summary.csv   (B1, B3)
  results/eval/metrics/20260901-105021/scores_corrected.csv (B2; *_intent is
      byte-identical to scores.csv -- verified -- so clip_intent B2 is
      file-independent)

Output: results/eval/paired_stats/<ts>/{stats.csv,meta.json,stats.md}

    envs/eval_metrics/bin/python scripts/eval/paired_stats.py
"""

import csv
import datetime as _dt
import json
import math
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "eval"))
import final_ablation_sweep as S  # noqa: E402  (stdlib-only; for EN_PROMPTS)

NEUTRAL_SUMMARY = os.path.join(ROOT, "results", "eval", "neutral_scores",
                               "20260903-181726", "summary.csv")
WEEK6_SCORES = os.path.join(ROOT, "results", "eval", "metrics",
                            "20260901-105021", "scores_corrected.csv")
OUT_ROOT = os.path.join(ROOT, "results", "eval", "paired_stats")

BOOT_N = 10000
BOOT_SEED = 42
SUBSET_EXCL = {2, 13, 14}          # FIXED in Task 21 / Task 22 F3


# ----------------------------------------------------------------------------
# hand-rolled statistics
# ----------------------------------------------------------------------------
def _avg_ranks(a):
    """1-based average ranks (ties -> mean rank), like scipy.stats.rankdata."""
    a = np.asarray(a, float)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), float)
    sr = a[order]
    i = 0
    while i < len(a):
        j = i
        while j + 1 < len(a) and sr[j + 1] == sr[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def wilcoxon_signed_rank(x, y):
    """Two-sided Wilcoxon signed-rank on paired x,y.
    zero_method = 'wilcox' (drop d==0). Returns dict with:
      W (=min(W+,W-)), Wplus, Wminus, n (non-zero pairs), n_zero,
      p_exact  -- exact permutation p over iid sign flips of the rank vector
      p_normal -- normal approx, tie- and continuity-corrected
    """
    d = np.asarray(x, float) - np.asarray(y, float)
    n_zero = int(np.sum(d == 0))
    d = d[d != 0]
    n = len(d)
    if n == 0:
        return dict(W=float("nan"), Wplus=0.0, Wminus=0.0, n=0, n_zero=n_zero,
                    p_exact=float("nan"), p_normal=float("nan"))
    r = _avg_ranks(np.abs(d))
    Wplus = float(np.sum(r[d > 0]))
    Wminus = float(np.sum(r[d < 0]))
    W = min(Wplus, Wminus)
    S_tot = float(np.sum(r))

    # ---- exact: null = each rank included in W+ with prob 1/2 (iid signs).
    # ranks are multiples of 0.5 -> scale by 2 to integers, DP over sums.
    r2 = np.rint(r * 2).astype(int)
    max_s = int(r2.sum())
    dp = np.zeros(max_s + 1)
    dp[0] = 1.0
    for v in r2:
        nd = dp.copy()
        nd[v:] += dp[:max_s + 1 - v]
        dp = nd
    dp /= dp.sum()                       # probability over 2^n sign patterns
    cdf = np.cumsum(dp)
    T2 = int(round(W * 2))
    p_le = float(cdf[T2])                                  # P(W+ <= W)
    p_ge = float(dp[max_s - T2:].sum())                    # P(W+ >= S - W)
    p_exact = min(1.0, p_le + p_ge)

    # ---- normal approx, tie + continuity corrected
    mu = S_tot / 2.0
    # tie correction on |d|
    _, counts = np.unique(np.abs(d), return_counts=True)
    tie_term = float(np.sum(counts ** 3 - counts))
    var = (np.sum(r ** 2)) / 4.0        # exact var of W+ under iid signs = sum r_i^2 / 4
    # (equivalently n(n+1)(2n+1)/24 - tie_term/48 for integer ranks)
    sd = math.sqrt(var) if var > 0 else float("nan")
    z = (W - mu + 0.5) / sd if sd == sd and sd > 0 else float("nan")
    p_normal = 2.0 * _norm_sf(abs(z)) if z == z else float("nan")
    p_normal = min(1.0, p_normal) if p_normal == p_normal else float("nan")
    return dict(W=W, Wplus=Wplus, Wminus=Wminus, n=n, n_zero=n_zero,
                p_exact=p_exact, p_normal=p_normal, tie_term=tie_term)


def _norm_sf(z):
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def sign_test(x, y):
    """Exact two-sided sign test (binomial, p=0.5). Zeros dropped."""
    d = np.asarray(x, float) - np.asarray(y, float)
    n_zero = int(np.sum(d == 0))
    d = d[d != 0]
    n = len(d)
    k = int(np.sum(d > 0))
    if n == 0:
        return dict(n=0, n_pos=0, n_neg=0, n_zero=n_zero, p_exact=float("nan"))
    m = min(k, n - k)
    tail = sum(math.comb(n, i) for i in range(m + 1)) / (2.0 ** n)
    p = min(1.0, 2.0 * tail)
    return dict(n=n, n_pos=k, n_neg=n - k, n_zero=n_zero, p_exact=p)


def cohens_d_paired(x, y):
    d = np.asarray(x, float) - np.asarray(y, float)
    sd = d.std(ddof=1)
    return float(d.mean() / sd) if sd > 0 else float("nan")


def boot_ci_mean_diff(x, y, n=BOOT_N, seed=BOOT_SEED):
    d = np.asarray(x, float) - np.asarray(y, float)
    rng = np.random.default_rng(seed)
    m = len(d)
    idx = rng.integers(0, m, size=(n, m))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def pearson_r(x, y):
    return float(np.corrcoef(np.asarray(x, float), np.asarray(y, float))[0, 1])


def spearman_r(x, y):
    return pearson_r(_avg_ranks(x), _avg_ranks(y))


def boot_ci_r(x, y, method, n=BOOT_N, seed=BOOT_SEED):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    rng = np.random.default_rng(seed)
    m = len(x)
    fn = pearson_r if method == "pearson" else spearman_r
    out = np.empty(n)
    idx_all = rng.integers(0, m, size=(n, m))
    for i in range(n):
        idx = idx_all[i]
        out[i] = fn(x[idx], y[idx])
    out = out[np.isfinite(out)]
    lo, hi = np.percentile(out, [2.5, 97.5])
    return float(lo), float(hi)


# ----------------------------------------------------------------------------
def _load_neutral():
    rows = list(csv.DictReader(open(NEUTRAL_SUMMARY)))
    d = {}
    for r in rows:
        d[(int(r["item"]), r["backbone"])] = {
            k: float(r[k]) for k in ("clip_full", "clip_object",
                                     "imagereward_full", "imagereward_object",
                                     "frame_coverage_mean")}
    return d


def _load_week6_en():
    rows = list(csv.DictReader(open(WEEK6_SCORES)))
    idx = {p: i + 1 for i, p in enumerate(S.EN_PROMPTS)}
    out = {}   # (item, cond) -> dict
    for r in rows:
        if r["group"] != "EN":
            continue
        it = idx[r["prompt"]]
        out[(it, int(r["condition"]))] = {
            k: float(r[k]) for k in ("clip_intent", "clip_selfconsistency",
                                     "imagereward_intent", "imagereward_selfconsistency")}
    return out


def _paired_row(comparison, metric, subset, a, b):
    """a = 'treatment' (Hunyuan / cond k), b = 'baseline' (TripoSR / cond 1).
    diff = a - b."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    d = a - b
    w = wilcoxon_signed_rank(a, b)
    s = sign_test(a, b)
    lo, hi = boot_ci_mean_diff(a, b)
    p_head = w["p_exact"]
    return {
        "kind": "paired_diff", "comparison": comparison, "metric": metric,
        "subset": subset, "n_pairs": len(d),
        "mean_treatment": round(float(a.mean()), 6),
        "mean_baseline": round(float(b.mean()), 6),
        "mean_diff": round(float(d.mean()), 6),
        "sd_diff": round(float(d.std(ddof=1)), 6),
        "cohens_d_paired": round(cohens_d_paired(a, b), 4),
        "n_improve": int(np.sum(d > 0)), "n_worsen": int(np.sum(d < 0)),
        "n_tie": int(np.sum(d == 0)),
        "wilcoxon_W": round(w["W"], 2), "wilcoxon_Wplus": round(w["Wplus"], 2),
        "wilcoxon_Wminus": round(w["Wminus"], 2),
        "wilcoxon_p_exact": round(w["p_exact"], 6),
        "wilcoxon_p_normal": round(w["p_normal"], 6),
        "signtest_p_exact": round(s["p_exact"], 6),
        "signtest_pos_neg": f"{s['n_pos']}/{s['n_neg']}",
        "boot_ci_lo": round(lo, 6), "boot_ci_hi": round(hi, 6),
        "boot_resamples": BOOT_N, "boot_seed": BOOT_SEED,
        "r": "", "r_boot_ci_lo": "", "r_boot_ci_hi": "",
        "sig_0.05_wilcoxon_exact": bool(p_head < 0.05) if p_head == p_head else "",
        "sig_0.05_signtest": bool(s["p_exact"] < 0.05) if s["p_exact"] == s["p_exact"] else "",
    }


def _corr_row(subset, x, y):
    pr = pearson_r(x, y)
    sr = spearman_r(x, y)
    plo, phi = boot_ci_r(x, y, "pearson")
    slo, shi = boot_ci_r(x, y, "spearman")
    base = {
        "kind": "correlation",
        "comparison": "confound: frame_coverage_mean vs clip_object",
        "subset": subset, "n_pairs": len(x),
        "mean_treatment": "", "mean_baseline": "", "mean_diff": "", "sd_diff": "",
        "cohens_d_paired": "", "n_improve": "", "n_worsen": "", "n_tie": "",
        "wilcoxon_W": "", "wilcoxon_Wplus": "", "wilcoxon_Wminus": "",
        "wilcoxon_p_exact": "", "wilcoxon_p_normal": "", "signtest_p_exact": "",
        "signtest_pos_neg": "", "boot_ci_lo": "", "boot_ci_hi": "",
        "boot_resamples": BOOT_N, "boot_seed": BOOT_SEED,
        "sig_0.05_wilcoxon_exact": "", "sig_0.05_signtest": "",
    }
    out = []
    a = dict(base); a["metric"] = "pearson_r"; a["r"] = round(pr, 6)
    a["r_boot_ci_lo"] = round(plo, 6); a["r_boot_ci_hi"] = round(phi, 6)
    b = dict(base); b["metric"] = "spearman_r"; b["r"] = round(sr, 6)
    b["r_boot_ci_lo"] = round(slo, 6); b["r_boot_ci_hi"] = round(shi, 6)
    out += [a, b]
    return out


def main():
    N = _load_neutral()
    W6 = _load_week6_en()
    items_all = list(range(1, 21))
    items_sub = [i for i in items_all if i not in SUBSET_EXCL]

    rows = []

    # ---- B1: Hunyuan vs TripoSR (diff = Hunyuan - TripoSR) ----
    for metric, sec in (("clip_full", False), ("clip_object", False),
                        ("imagereward_full", True), ("imagereward_object", True)):
        for label, its in (("all20", items_all), ("subset17_excl_2_13_14", items_sub)):
            hy = [N[(i, "hunyuan")][metric] for i in its]
            tr = [N[(i, "triposr")][metric] for i in its]
            r = _paired_row("B1 Hunyuan-minus-TripoSR", metric, label, hy, tr)
            r["primary_or_secondary"] = "secondary" if sec else "primary"
            rows.append(r)

    # ---- B2: ablation cond k vs cond 1, EN, clip_intent (diff = condk - cond1) ----
    for k in (2, 3, 4):
        pairs = [(i, W6[(i, k)]["clip_intent"], W6[(i, 1)]["clip_intent"])
                 for i in items_all if (i, k) in W6 and (i, 1) in W6]
        its = [p[0] for p in pairs]
        dropped = [i for i in items_all if i not in its]
        ck = [p[1] for p in pairs]
        c1 = [p[2] for p in pairs]
        r = _paired_row(f"B2 cond{k}-minus-cond1", "clip_intent",
                        f"EN_pairwise_complete_n{len(pairs)}", ck, c1)
        r["primary_or_secondary"] = "primary"
        r["dropped_items"] = ";".join(f"item{i}" for i in dropped) or "none"
        rows.append(r)

    # ---- B3: confound correlations coverage vs clip_object ----
    cov_pool, co_pool = [], []
    for bk in ("triposr", "hunyuan"):
        cov = [N[(i, bk)]["frame_coverage_mean"] for i in items_all]
        co = [N[(i, bk)]["clip_object"] for i in items_all]
        cov_pool += cov
        co_pool += co
        for rr in _corr_row(bk, cov, co):
            rr["primary_or_secondary"] = "confound-check"
            rows.append(rr)
    for rr in _corr_row("pooled_n40", cov_pool, co_pool):
        rr["primary_or_secondary"] = "confound-check"
        rows.append(rr)

    # ---- write ----
    ts = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = os.path.join(OUT_ROOT, ts)
    os.makedirs(out_dir, exist_ok=True)

    cols = ["kind", "primary_or_secondary", "comparison", "metric", "subset",
            "n_pairs", "mean_treatment", "mean_baseline", "mean_diff", "sd_diff",
            "cohens_d_paired", "n_improve", "n_worsen", "n_tie",
            "wilcoxon_W", "wilcoxon_Wplus", "wilcoxon_Wminus",
            "wilcoxon_p_exact", "wilcoxon_p_normal",
            "signtest_p_exact", "signtest_pos_neg",
            "boot_ci_lo", "boot_ci_hi", "boot_resamples", "boot_seed",
            "r", "r_boot_ci_lo", "r_boot_ci_hi",
            "sig_0.05_wilcoxon_exact", "sig_0.05_signtest", "dropped_items"]
    with open(os.path.join(out_dir, "stats.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)

    commit = None
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                         cwd=ROOT, text=True).strip()
    except Exception:
        pass
    meta = {
        "task": "TASK 26 Part B -- paired statistics over existing CSVs (read-only)",
        "generated": _dt.datetime.now().isoformat(timespec="seconds"),
        "commit": commit,
        "inputs": {
            "B1_B3_neutral_summary": NEUTRAL_SUMMARY,
            "B2_week6_scores": WEEK6_SCORES,
            "note_intent_columns": "clip_intent / imagereward_intent are byte-identical "
                                   "in scores.csv and scores_corrected.csv (verified); "
                                   "B2 uses clip_intent so it is file-independent.",
        },
        "bootstrap": {"resamples": BOOT_N, "seed": BOOT_SEED,
                      "method": "percentile (2.5/97.5)",
                      "rng": "numpy.random.default_rng(42), re-seeded per (comparison,metric,subset) cell "
                             "so every stats.csv row is independently reproducible"},
        "scipy_available_in_envs_eval_metrics": False,
        "implementations": {
            "wilcoxon": "exact via DP over the null iid-sign-flip distribution of the rank "
                        "vector (ranks x2 -> integers); zero-diffs dropped (zero_method=wilcox); "
                        "W = min(W+,W-); p_normal = tie+continuity-corrected normal approx (cross-check)",
            "sign_test": "exact two-sided binomial p=0.5, doubling method (== scipy binomtest for symmetric null)",
            "cohens_d_paired": "mean(diff) / sd(diff, ddof=1)  (a.k.a. d_z)",
            "pearson": "numpy.corrcoef", "spearman": "Pearson on average ranks",
        },
        "subset17_excluded_items": sorted(SUBSET_EXCL),
        "en14c2": "EN item 14 condition 2 absent (TripoSR marching-cubes failure, no renders); "
                  "B2 cond2-vs-cond1 is pairwise-complete n=19, item14 dropped.",
        "alpha": 0.05,
        "headline_test": "Wilcoxon signed-rank exact p (two-sided)",
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    _write_md(out_dir, rows)
    print(f"[paired_stats] wrote {out_dir}/{{stats.csv,meta.json,stats.md}}")
    _print_console(rows)


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def _write_md(out_dir, rows):
    L = ["# TASK 26 Part B -- paired statistics", ""]
    L.append("Headline test = Wilcoxon signed-rank **exact** two-sided p. "
             "alpha = 0.05. Bootstrap: 10,000 resamples, seed 42, percentile.")
    L.append("")
    for sec_name, keep in (("B1 -- Hunyuan vs TripoSR (neutral renders); diff = Hunyuan - TripoSR",
                            lambda r: r["comparison"].startswith("B1")),
                           ("B2 -- Ablation cond k vs cond 1 (EN, clip_intent); diff = condk - cond1",
                            lambda r: r["comparison"].startswith("B2")),
                           ("B3 -- Confound: frame_coverage_mean vs clip_object",
                            lambda r: r["kind"] == "correlation")):
        L.append(f"## {sec_name}")
        L.append("")
        sub = [r for r in rows if keep(r)]
        if sub and sub[0]["kind"] == "paired_diff":
            L.append("| metric | subset | n | mean diff | sd | Cohen d | +/-/tie | "
                     "Wilcoxon W | p exact | p normal | sign p | boot 95% CI | sig@.05 |")
            L.append("|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--|--|")
            for r in sub:
                L.append(
                    f"| {r['metric']} | {r['subset']} | {r['n_pairs']} | "
                    f"{r['mean_diff']:+.4f} | {r['sd_diff']:.4f} | {r['cohens_d_paired']:+.3f} | "
                    f"{r['n_improve']}/{r['n_worsen']}/{r['n_tie']} | {r['wilcoxon_W']:.1f} | "
                    f"{r['wilcoxon_p_exact']:.4f} | {r['wilcoxon_p_normal']:.4f} | "
                    f"{r['signtest_p_exact']:.4f} | "
                    f"[{r['boot_ci_lo']:+.4f}, {r['boot_ci_hi']:+.4f}] | "
                    f"{'YES' if r['sig_0.05_wilcoxon_exact'] is True else 'no'} |")
        else:
            L.append("| subset | metric | n | r | boot 95% CI |")
            L.append("|---|---|--:|--:|--|")
            for r in sub:
                L.append(f"| {r['subset']} | {r['metric']} | {r['n_pairs']} | "
                         f"{r['r']:+.4f} | [{r['r_boot_ci_lo']:+.4f}, {r['r_boot_ci_hi']:+.4f}] |")
        L.append("")
    open(os.path.join(out_dir, "stats.md"), "w").write("\n".join(L))


def _print_console(rows):
    print("\n=== paired_diff ===")
    for r in rows:
        if r["kind"] != "paired_diff":
            continue
        print(f"{r['comparison']:26} {r['metric']:20} {r['subset']:34} "
              f"n={r['n_pairs']:2}  diff={r['mean_diff']:+.4f}  d={r['cohens_d_paired']:+.3f}  "
              f"+/-/=:{r['n_improve']}/{r['n_worsen']}/{r['n_tie']}  "
              f"W={r['wilcoxon_W']:.1f}  p_exact={r['wilcoxon_p_exact']:.4f}  "
              f"p_norm={r['wilcoxon_p_normal']:.4f}  sign_p={r['signtest_p_exact']:.4f}  "
              f"CI=[{r['boot_ci_lo']:+.4f},{r['boot_ci_hi']:+.4f}]  "
              f"sig={r['sig_0.05_wilcoxon_exact']}")
    print("\n=== correlation ===")
    for r in rows:
        if r["kind"] != "correlation":
            continue
        print(f"{r['subset']:14} {r['metric']:12} n={r['n_pairs']:2}  r={r['r']:+.4f}  "
              f"CI=[{r['r_boot_ci_lo']:+.4f},{r['r_boot_ci_hi']:+.4f}]")


if __name__ == "__main__":
    main()

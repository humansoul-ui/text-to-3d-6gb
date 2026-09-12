"""TASK 34B -- per-item noise floor, applied to the existing claims.

Pure arithmetic over data already on disk. No GPU, no new pipeline runs.

Sources (all read-only):
  * results/eval/noise_floor_expansion/20260912-000230/meta.json
      -- per-item mean clip_intent / sd (Task 34, n=20 items x 6 seeds)
  * results/eval/resampling_control/20260911-134249/meta_precommit.json
      -- Arm-1 rejected/accepted item lists, Arm-3 random-gate item list
  * results/eval/resampling_control/20260911-134249/report.json
      -- Arm-1 / Arm-3 mean_delta effect sizes
  * results/eval/neutral_scores/20260903-181726/summary.csv
      -- per-item Hunyuan vs TripoSR clip_object (Week 7 benchmark)

Output: results/eval/per_item_noise/<ts>/{report.json, table.csv, meta.json}

    envs/eval_metrics/bin/python scripts/eval/per_item_noise.py
"""

import csv
import datetime as _dt
import itertools
import json
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "eval"))
import final_ablation_sweep as S  # noqa: E402

NOISE_FLOOR_META = os.path.join(ROOT, "results", "eval", "noise_floor_expansion",
                                "20260912-000230", "meta.json")
RESAMPLING_PRECOMMIT = os.path.join(ROOT, "results", "eval", "resampling_control",
                                    "20260911-134249", "meta_precommit.json")
RESAMPLING_REPORT = os.path.join(ROOT, "results", "eval", "resampling_control",
                                 "20260911-134249", "report.json")
NEUTRAL_SUMMARY = os.path.join(ROOT, "results", "eval", "neutral_scores",
                               "20260903-181726", "summary.csv")
OUT_ROOT = os.path.join(ROOT, "results", "eval", "per_item_noise")

ITEMS = list(range(1, 21))


def _commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                       text=True).strip()
    except Exception:
        return None


def load_per_item_noise():
    m = json.load(open(NOISE_FLOOR_META))
    pi = m["summary"]["per_item"]
    mean = {int(k): v["mean"] for k, v in pi.items()}
    sd = {int(k): v["sd_ddof1"] for k, v in pi.items()}
    return mean, sd


def load_resampling():
    pre = json.load(open(RESAMPLING_PRECOMMIT))
    rep = json.load(open(RESAMPLING_REPORT))
    return pre, rep


def load_hunyuan_gap():
    rows = {}
    with open(NEUTRAL_SUMMARY) as f:
        for row in csv.DictReader(f):
            rows.setdefault(int(row["item"]), {})[row["backbone"]] = float(row["clip_object"])
    return {item: v["hunyuan"] - v["triposr"] for item, v in rows.items()}


def avg_rank(values):
    """Mid-rank (average rank for ties), ascending."""
    arr = np.asarray(values, dtype=float)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(len(arr))
    sorted_vals = arr[order]
    i = 0
    n = len(arr)
    while i < n:
        j = i
        while j + 1 < n and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        avg = (i + 1 + j + 1) / 2.0  # 1-indexed rank average over tie block
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def exact_mann_whitney(group_a, group_b):
    """Exact two-sided Mann-Whitney via full enumeration of the rank-sum
    permutation distribution (conditional on the observed ties). Returns
    (U_a, p_two_sided)."""
    all_vals = list(group_a) + list(group_b)
    n1, n2 = len(group_a), len(group_b)
    n = n1 + n2
    ranks = avg_rank(all_vals)
    obs_rank_sum_a = sum(ranks[:n1])
    U_a = obs_rank_sum_a - n1 * (n1 + 1) / 2.0

    idx = list(range(n))
    null_sums = []
    for combo in itertools.combinations(idx, n1):
        null_sums.append(sum(ranks[i] for i in combo))
    null_sums = np.asarray(null_sums)

    n_total = len(null_sums)
    n_le = np.sum(null_sums <= obs_rank_sum_a)
    n_ge = np.sum(null_sums >= obs_rank_sum_a)
    p_two = 2 * min(n_le, n_ge) / n_total
    p_two = min(p_two, 1.0)
    return float(U_a), float(p_two), n_total


def bootstrap_corr_ci(x, y, n_resamples=10000, seed=42):
    rng = np.random.default_rng(seed)
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    n = len(x)
    boots = np.empty(n_resamples)
    for i in range(n_resamples):
        idx = rng.integers(0, n, n)
        boots[i] = np.corrcoef(x[idx], y[idx])[0, 1]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(lo), float(hi)


def partial_corr(x, y, z):
    """Partial correlation of x with y, controlling for z (closed form)."""
    rxy = np.corrcoef(x, y)[0, 1]
    rxz = np.corrcoef(x, z)[0, 1]
    rzy = np.corrcoef(z, y)[0, 1]
    denom = np.sqrt((1 - rxz ** 2) * (1 - rzy ** 2))
    return float((rxy - rxz * rzy) / denom)


def main():
    ts = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = os.path.join(OUT_ROOT, ts)
    os.makedirs(out_dir, exist_ok=True)

    mean_ci, sd_ci = load_per_item_noise()
    pre, rep = load_resampling()
    gap = load_hunyuan_gap()

    rejected = pre["arm1_rejected_items"]
    accepted = pre["arm1_accepted_items"]
    arm3_items = pre["arm3_random_items"]
    arm1_effect = rep["arm1_inspector_selected"]["mean_delta"]
    arm3_effect = rep["arm3_random_gate"]["mean_delta"]

    assert sorted(rejected + accepted) == ITEMS, "rejected+accepted must partition all 20 items"

    # ---------------- PART A ----------------
    rejected_sds = [sd_ci[i] for i in rejected]
    accepted_sds = [sd_ci[i] for i in accepted]
    arm3_sds = [sd_ci[i] for i in arm3_items]

    mean_rejected_sd = float(np.mean(rejected_sds))
    mean_accepted_sd = float(np.mean(accepted_sds))
    mean_arm3_sd = float(np.mean(arm3_sds))

    U_a, p_mw, n_perms = exact_mann_whitney(rejected_sds, accepted_sds)
    diff_means = mean_rejected_sd - mean_accepted_sd

    part_a = dict(
        rejected_items=rejected,
        rejected_per_item_sd={i: sd_ci[i] for i in rejected},
        mean_rejected_sd=round(mean_rejected_sd, 6),
        accepted_items=accepted,
        mean_accepted_sd=round(mean_accepted_sd, 6),
        diff_means_rejected_minus_accepted=round(diff_means, 6),
        mann_whitney_exact=dict(U_rejected=U_a, p_two_sided=p_mw,
                                n_permutations_enumerated=n_perms,
                                n1_rejected=len(rejected), n2_accepted=len(accepted)),
        arm1_effect_mean_delta=arm1_effect,
        arm1_effect_vs_own_group_sd_ratio=round(arm1_effect / mean_rejected_sd, 4),
        arm3_random_gate_items=arm3_items,
        arm3_per_item_sd={i: sd_ci[i] for i in arm3_items},
        mean_arm3_sd=round(mean_arm3_sd, 6),
        arm3_effect_mean_delta=arm3_effect,
        arm3_effect_vs_own_group_sd_ratio=round(arm3_effect / mean_arm3_sd, 4),
    )

    # ---------------- PART B ----------------
    means_arr = np.array([mean_ci[i] for i in ITEMS])
    sds_arr = np.array([sd_ci[i] for i in ITEMS])
    reject_flag = np.array([1 if i in rejected else 0 for i in ITEMS])

    pb_mean = float(np.corrcoef(means_arr, reject_flag)[0, 1])
    pb_sd = float(np.corrcoef(sds_arr, reject_flag)[0, 1])
    pc_mean_ctrl_sd = partial_corr(means_arr, reject_flag, sds_arr)
    pc_sd_ctrl_mean = partial_corr(sds_arr, reject_flag, means_arr)

    lowest7_by_mean = set(sorted(ITEMS, key=lambda i: mean_ci[i])[:7])
    highest7_by_sd = set(sorted(ITEMS, key=lambda i: -sd_ci[i])[:7])
    rejected_set = set(rejected)

    part_b = dict(
        per_item_mean={i: mean_ci[i] for i in ITEMS},
        per_item_sd={i: sd_ci[i] for i in ITEMS},
        mean_sd_correlation_pearson=round(float(np.corrcoef(means_arr, sds_arr)[0, 1]), 4),
        point_biserial_reject_vs_mean=round(pb_mean, 4),
        point_biserial_reject_vs_sd=round(pb_sd, 4),
        partial_corr_mean_controlling_sd=round(pc_mean_ctrl_sd, 4),
        partial_corr_sd_controlling_mean=round(pc_sd_ctrl_mean, 4),
        overlap_rejected_vs_lowest7_by_mean=sorted(rejected_set & lowest7_by_mean),
        n_overlap_lowest_mean=len(rejected_set & lowest7_by_mean),
        overlap_rejected_vs_highest7_by_sd=sorted(rejected_set & highest7_by_sd),
        n_overlap_highest_sd=len(rejected_set & highest7_by_sd),
        limits_note=("n=20 with 7 positives; mean and sd are themselves correlated at "
                     "r=-0.7256 (Task 34), so partial correlations share ~53% of variance "
                     "between the two predictors (1-r^2=0.4735 unique on each side). This "
                     "sample size cannot cleanly attribute selection to one predictor over "
                     "the other beyond what is reported above."),
    )

    # ---------------- PART C ----------------
    gap_arr = np.array([gap[i] for i in ITEMS])
    r_gap_sd = float(np.corrcoef(gap_arr, sds_arr)[0, 1])
    ci_lo, ci_hi = bootstrap_corr_ci(gap_arr, sds_arr, n_resamples=10000, seed=42)

    part_c = dict(
        per_item_gap_hunyuan_minus_triposr={i: round(gap[i], 6) for i in ITEMS},
        per_item_clip_intent_sd={i: sd_ci[i] for i in ITEMS},
        pearson_r=round(r_gap_sd, 4),
        bootstrap_ci_95=[round(ci_lo, 4), round(ci_hi, 4)],
    )

    # ---------------- PART D ----------------
    sd_rank = {i: int(r) for i, r in zip(ITEMS, avg_rank([sd_ci[i] for i in ITEMS]))}
    # avg_rank is ascending (1 = lowest sd); ties would give non-integer, none expected here
    table_rows = []
    for i in ITEMS:
        table_rows.append(dict(
            item=i, prompt=S.EN_PROMPTS[i - 1],
            mean_clip_intent=round(mean_ci[i], 6),
            per_item_sd=round(sd_ci[i], 6),
            sd_rank_ascending=sd_rank[i],
            inspector_rejected=(i in rejected_set),
            hunyuan_minus_triposr_clip_object_gap=round(gap[i], 6),
        ))

    with open(os.path.join(out_dir, "table.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table_rows[0].keys()))
        w.writeheader()
        for r in table_rows:
            w.writerow(r)

    report = dict(part_a=part_a, part_b=part_b, part_c=part_c, part_d_table=table_rows)
    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=2)

    meta = dict(
        task="TASK 34B -- per-item noise floor, applied to the existing claims",
        generated=_dt.datetime.now().isoformat(timespec="seconds"),
        commit=_commit(),
        sources=dict(noise_floor_meta=os.path.relpath(NOISE_FLOOR_META, ROOT),
                     resampling_precommit=os.path.relpath(RESAMPLING_PRECOMMIT, ROOT),
                     resampling_report=os.path.relpath(RESAMPLING_REPORT, ROOT),
                     neutral_summary=os.path.relpath(NEUTRAL_SUMMARY, ROOT)),
        note="Pure arithmetic over existing data. No GPU, no new pipeline runs.",
    )
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    # ---------------- console ----------------
    print(f"[per_item_noise] wrote {out_dir}/{{report.json,table.csv,meta.json}}\n")

    print("=== PART A: verifier-loop groups vs their own noise ===")
    print(f"rejected items {rejected}: per-item sd = "
          f"{[round(sd_ci[i],4) for i in rejected]}  mean={mean_rejected_sd:.6f}")
    print(f"accepted items {accepted}: mean sd={mean_accepted_sd:.6f}")
    print(f"diff (rejected-accepted) = {diff_means:.6f}")
    print(f"Mann-Whitney exact: U_rejected={U_a}, p_two_sided={p_mw:.6f} "
          f"(n1={len(rejected)}, n2={len(accepted)}, {n_perms} permutations enumerated)")
    print(f"Arm-1 effect (+{arm1_effect}) / own-group mean sd ({mean_rejected_sd:.6f}) "
          f"= ratio {part_a['arm1_effect_vs_own_group_sd_ratio']}")
    print(f"Arm-3 random-gate items {arm3_items}: per-item sd = "
          f"{[round(sd_ci[i],4) for i in arm3_items]}  mean={mean_arm3_sd:.6f}")
    print(f"Arm-3 effect (+{arm3_effect}) / own-group mean sd ({mean_arm3_sd:.6f}) "
          f"= ratio {part_a['arm3_effect_vs_own_group_sd_ratio']}")

    print("\n=== PART B: noisy vs low-scoring selection ===")
    print(f"point-biserial r(reject, mean)={pb_mean:.4f}   r(reject, sd)={pb_sd:.4f}")
    print(f"partial r(mean, reject | sd)={pc_mean_ctrl_sd:.4f}   "
          f"partial r(sd, reject | mean)={pc_sd_ctrl_mean:.4f}")
    print(f"overlap: rejected set ({sorted(rejected_set)}) vs 7-lowest-mean "
          f"{sorted(lowest7_by_mean)} -> {part_b['n_overlap_lowest_mean']}/7")
    print(f"overlap: rejected set vs 7-highest-sd {sorted(highest7_by_sd)} -> "
          f"{part_b['n_overlap_highest_sd']}/7")
    print(f"LIMITS: {part_b['limits_note']}")

    print("\n=== PART C: Hunyuan-TripoSR gap vs clip_intent noise ===")
    print(f"pearson r={r_gap_sd:.4f}  bootstrap 95% CI=[{ci_lo:.4f}, {ci_hi:.4f}]")

    print(f"\n=== PART D: table written to {out_dir}/table.csv ({len(table_rows)} rows) ===")


if __name__ == "__main__":
    main()

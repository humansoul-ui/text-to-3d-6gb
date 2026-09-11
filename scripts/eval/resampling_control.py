"""TASK 30 -- resampling control for the inspector loop (supervisor item B1-B5).

Three arms, same 20 EN held-out items, condition-3 pipeline
(--use-refiner --use-sparse-cond, backbone triposr):

  ARM 1  INSPECTOR-SELECTED  -- existing cond-4 data, NOT re-run. Items where
         the verify loop rejected iter0 and regenerated (a REVISE prompt at
         the SAME seed 42, per the pipeline's actual mechanism -- this is
         NOT a new-seed resample, see the meta.json note).
  ARM 2  ACCEPTED-ALSO-RESAMPLED -- new runs. Items the inspector accepted at
         iter0, resampled once anyway (inspector not involved at all: this
         is a plain condition-3 run) at a NEW seed 101, same prompt text.
  ARM 3  RANDOM GATE -- new runs. A fixed-seed (1234) uniform random draw of
         items from all 20, resampled once at seed 101, same prompt text.
         Does not look at any image or verdict.

Arms 2 and 3 differ from each other ONLY in which items were selected -- same
generation seed (101), same prompt (the pipeline's own greedy refiner output,
unchanged), same flags. Where an item is selected by both arms' selection
rules, ONE run is reused for both (deterministic: same seed+prompt+flags ->
byte-identical output per the Task-28 Part A gate) rather than wastefully
regenerating it twice.

PRE-COMMITMENT (written to meta.json before any new run fires):
see PRECOMMIT below, verbatim from the task.

Ground-truth discrepancy vs the task's stated premise (also recorded in
meta.json, computed BEFORE any new run, from the ALREADY-EXISTING sweep
20260831-095548 -- read-only, no re-run of Arm 1):
  The task's WHY section states "6 of 20 rejected... resampled". The actual
  EN cond-4 data (results/eval/final_ablation_sweep/20260831-095548/summary.csv,
  iters_used) shows 7 items were rejected at iter0 and regenerated
  ({2,9,10,13,14,15,17}), not 6, and 13 were accepted at iter0 without
  regeneration, not 14. This script uses the ACTUAL counts (7 / 13), and
  sizes Arm 3 to 7 (matching Arm 1's REAL budget, per the task's own stated
  rule "Budget matches Arm 1 exactly") rather than the literal "6" in the
  task text, which was computed from the same mistaken premise. No item is
  dropped or added to force a match to 6/14 -- that would be exactly the
  post-hoc adjustment the pre-commitment forbids.

Scoring reuses scripts/eval/compute_metrics.py's load_clip / clip_scores
unchanged (same CLIP model dir, same ref_intent = S.EN_PROMPTS[item-1], same
mean-over-6-views). compute_metrics.py is NOT modified.

Statistics reuse scripts/eval/paired_stats.py's hand-rolled
wilcoxon_signed_rank / cohens_d_paired / boot_ci_mean_diff / pearson_r /
spearman_r / boot_ci_r unchanged (no scipy in envs/eval_metrics).

Resumable: results/eval/resampling_control/<ts>/runs.tsv appended per run;
'ok' rows are skipped on re-invocation.

    envs/eval_metrics/bin/python scripts/eval/resampling_control.py
"""

import csv
import datetime as _dt
import json
import os
import random
import re
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "eval"))
import final_ablation_sweep as S                                   # noqa: E402
from compute_metrics import load_clip, clip_scores, CLIP_W, CLIP_PATH  # noqa: E402
from paired_stats import (wilcoxon_signed_rank, cohens_d_paired,       # noqa: E402
                           boot_ci_mean_diff, pearson_r, spearman_r, boot_ci_r)

RUN_BASELINE = os.path.join(ROOT, "scripts", "run_baseline.py")
SWEEP_SUMMARY = os.path.join(ROOT, "results", "eval", "final_ablation_sweep",
                             "20260831-095548", "summary.csv")
MAIN_SCORES = os.path.join(ROOT, "results", "eval", "metrics", "20260901-105021",
                           "scores_corrected.csv")
OUT_ROOT = os.path.join(ROOT, "results", "eval", "resampling_control")

GEN_SEED = 101          # every new resample in Arms 2 and 3 (fixed, not varied per item)
BASE_SEED = 42           # existing cond-3 / cond-4 runs
SELECTION_SEED = 1234    # Arm-3 random-gate item selection RNG
BOOT_N = 10000
BOOT_SEED = 42

PRECOMMIT = (
    "Whatever these experiments return will be reported as-is. No re-runs to "
    "chase a preferred outcome, no post-hoc exclusion of items, no adjustment "
    "of the random gate's seed or budget after seeing results. If the result "
    "shows the inspector adds nothing over random resampling, that is the "
    "reported finding."
)


def _commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                       text=True).strip()
    except Exception:
        return None


# ----------------------------------------------------------------------------
# Ground truth from the EXISTING sweep (read-only; Arm 1 is extracted, not re-run)
# ----------------------------------------------------------------------------
def load_arm1_ground_truth():
    rows = list(csv.DictReader(open(SWEEP_SUMMARY)))
    en4 = [r for r in rows if r["lang"] == "en" and r["cond"] == "4"]
    rejected = sorted(int(r["item"]) for r in en4 if r["iters_used"] == "2")
    accepted = sorted(int(r["item"]) for r in en4 if r["iters_used"] == "1")
    assert len(rejected) + len(accepted) == 20
    return rejected, accepted


def load_cond_scores():
    """EN clip_intent by (item, condition) from the main corrected scores file."""
    idx = {p: i + 1 for i, p in enumerate(S.EN_PROMPTS)}
    d = {}
    for r in csv.DictReader(open(MAIN_SCORES)):
        if r["group"] == "EN":
            d[(idx[r["prompt"]], int(r["condition"]))] = float(r["clip_intent"])
    return d


# ----------------------------------------------------------------------------
# resampling runs (Arms 2 + 3 share a run pool keyed by item, since both use
# the identical mechanism: condition-3 pipeline, same prompt, seed 101)
# ----------------------------------------------------------------------------
def _load_state(tsv):
    st = {}
    if os.path.isfile(tsv):
        with open(tsv) as f:
            for row in csv.DictReader(f):
                st[int(row["item"])] = row
    return st


def _append(tsv, row):
    new = not os.path.isfile(tsv)
    with open(tsv, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["item", "seed", "status", "run_dir", "wall_s"])
        if new:
            w.writeheader()
        w.writerow(row)


def _renders_ok(run_dir):
    rd = os.path.join(run_dir, "renders")
    return os.path.isdir(rd) and sum(
        1 for f in os.listdir(rd) if f.lower().endswith(".png")) >= 6


def run_one(item, seed, log_dir):
    prompt = S.EN_PROMPTS[item - 1]
    cmd = ["python3", RUN_BASELINE, "--prompt", prompt,
           "--use-refiner", "--use-sparse-cond", "--seed", str(seed)]
    t0 = time.time()
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    dt = time.time() - t0
    logf = os.path.join(log_dir, f"item{item:02d}_seed{seed}.log")
    with open(logf, "w") as f:
        f.write(" ".join(cmd) + "\n\n" + p.stdout + "\n--- stderr ---\n" + p.stderr)

    run_dir = ""
    m = re.search(r"FINAL MESH\s*:\s*(.+?)/mesh\.obj", p.stdout)
    if m:
        run_dir = m.group(1).strip()
    else:
        m = re.search(r"RENDERS DIR:\s*(\S+)", p.stdout)
        if m:
            rd = m.group(1).strip()
            run_dir = os.path.dirname(rd) if rd.rstrip("/").endswith("renders") else rd
    run_dir = os.path.abspath(run_dir) if run_dir else ""

    if p.returncode == 0 and run_dir and _renders_ok(run_dir):
        return dict(item=item, seed=seed, status="ok",
                    run_dir=os.path.relpath(run_dir, ROOT), wall_s=round(dt, 1))
    reason = f"rc={p.returncode} run_dir={run_dir or 'UNPARSED'}"
    for ln in reversed((p.stderr or p.stdout).strip().splitlines()):
        if "Traceback" in ln or "Error" in ln or "SystemExit" in ln or "ABORT" in ln:
            reason += " | " + ln.strip()[:200]
            break
    return dict(item=item, seed=seed, status=f"FAIL {reason}",
                run_dir=os.path.relpath(run_dir, ROOT) if run_dir else "", wall_s=round(dt, 1))


def bootstrap_ci_two_sample_mean_diff(a, b, n=BOOT_N, seed=BOOT_SEED):
    """Unpaired: bootstrap CI for mean(a) - mean(b), independent resampling."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    rng = np.random.default_rng(seed)
    idx_a = rng.integers(0, len(a), size=(n, len(a)))
    idx_b = rng.integers(0, len(b), size=(n, len(b)))
    diffs = a[idx_a].mean(axis=1) - b[idx_b].mean(axis=1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(lo), float(hi)


def mann_whitney_u(a, b):
    """Exact-ish two-sided Mann-Whitney U via normal approx (n's are small;
    reported alongside the bootstrap CI, not as the sole test)."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    all_vals = np.concatenate([a, b])
    ranks = np.empty(len(all_vals))
    order = np.argsort(all_vals, kind="mergesort")
    sr = all_vals[order]
    i = 0
    while i < len(all_vals):
        j = i
        while j + 1 < len(all_vals) and sr[j + 1] == sr[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    r_a = ranks[: len(a)].sum() if False else ranks[np.isin(np.arange(len(all_vals)),
                                                             np.arange(len(a)))].sum()
    n1, n2 = len(a), len(b)
    r1 = ranks[:n1].sum()
    u1 = r1 - n1 * (n1 + 1) / 2.0
    u2 = n1 * n2 - u1
    u = min(u1, u2)
    mu = n1 * n2 / 2.0
    _, counts = np.unique(all_vals, return_counts=True)
    tie_term = np.sum(counts ** 3 - counts)
    var = (n1 * n2 / 12.0) * ((n1 + n2 + 1) - tie_term / ((n1 + n2) * (n1 + n2 - 1)))
    sd = var ** 0.5 if var > 0 else float("nan")
    import math
    z = (u - mu) / sd if sd == sd and sd > 0 else float("nan")
    p = 2 * 0.5 * math.erfc(abs(z) / math.sqrt(2)) if z == z else float("nan")
    p = min(1.0, p) if p == p else float("nan")
    return dict(U=float(u), z=float(z) if z == z else None, p_normal=p, n1=n1, n2=n2)


def arm_stats(new_vals, orig_vals):
    new_vals = list(new_vals)
    orig_vals = list(orig_vals)
    deltas = [n - o for n, o in zip(new_vals, orig_vals)]
    n = len(deltas)
    n_imp = sum(1 for d in deltas if d > 0)
    n_wor = sum(1 for d in deltas if d < 0)
    n_tie = sum(1 for d in deltas if d == 0)
    mean_d = float(np.mean(deltas))
    sd_d = float(np.std(deltas, ddof=1)) if n > 1 else float("nan")
    wil = wilcoxon_signed_rank(new_vals, orig_vals)
    ci = boot_ci_mean_diff(new_vals, orig_vals, n=BOOT_N, seed=BOOT_SEED)
    d_cohen = cohens_d_paired(new_vals, orig_vals)
    return dict(n=n, mean_delta=round(mean_d, 6), sd_delta=round(sd_d, 6) if sd_d == sd_d else None,
                n_improved=n_imp, n_worsened=n_wor, n_tied=n_tie,
                wilcoxon_p_exact=wil["p_exact"], wilcoxon_W=wil["W"], wilcoxon_n=wil["n"],
                cohens_d=round(d_cohen, 4) if d_cohen == d_cohen else None,
                boot_ci95=[round(ci[0], 6), round(ci[1], 6)],
                deltas=[round(x, 6) for x in deltas],
                new_vals=[round(x, 6) for x in new_vals],
                orig_vals=[round(x, 6) for x in orig_vals])


def main():
    rejected, accepted = load_arm1_ground_truth()
    print(f"[ground truth] Arm-1 rejected-at-iter0 items (n={len(rejected)}): {rejected}")
    print(f"[ground truth] Arm-1 accepted-at-iter0 items (n={len(accepted)}): {accepted}")
    if len(rejected) != 6:
        print(f"[NOTE] task premise said 6 rejected / 14 accepted; ACTUAL is "
              f"{len(rejected)} rejected / {len(accepted)} accepted. Using actual "
              f"counts throughout, per pre-commitment (no forcing data to match "
              f"a stated premise).")

    arm3_items = sorted(random.Random(SELECTION_SEED).sample(range(1, 21), len(rejected)))
    print(f"[PRE-REGISTERED] Arm-3 random gate selection (seed={SELECTION_SEED}, "
          f"k={len(rejected)}, from all 20): {arm3_items}")

    ts = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = os.path.join(OUT_ROOT, ts)
    # resume: reuse newest incomplete dir if present
    prior = sorted(d for d in os.listdir(OUT_ROOT)
                   if os.path.isdir(os.path.join(OUT_ROOT, d))) if os.path.isdir(OUT_ROOT) else []
    meta_path = None
    for d in reversed(prior):
        cand_meta = os.path.join(OUT_ROOT, d, "meta_precommit.json")
        if os.path.isfile(cand_meta):
            prev = json.load(open(cand_meta))
            if prev.get("arm1_rejected_items") == rejected and \
                    prev.get("arm3_random_items") == arm3_items:
                out_dir = os.path.join(OUT_ROOT, d)
                meta_path = cand_meta
                ts = d
        break
    log_dir = os.path.join(out_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    runs_tsv = os.path.join(out_dir, "runs.tsv")
    if meta_path is None:
        meta_path = os.path.join(out_dir, "meta_precommit.json")
        precommit_doc = dict(
            task="TASK 30 -- resampling control for the inspector loop",
            precommitment=PRECOMMIT,
            written_before_any_new_run=_dt.datetime.now().isoformat(timespec="seconds"),
            commit_at_precommit_time=_commit(),
            discrepancy_note=(
                "Task premise stated 6 rejected / 14 accepted EN cond-4 items. "
                "Ground truth from results/eval/final_ablation_sweep/20260831-095548/"
                "summary.csv (iters_used field) is 7 rejected / 13 accepted. Using "
                "actual counts; Arm 3 sized to match Arm 1's REAL budget (7), per "
                "the task's own stated rule, not the literal '6' in the task text."
            ),
            arm1_rejected_items=rejected,
            arm1_accepted_items=accepted,
            arm3_selection_seed=SELECTION_SEED,
            arm3_random_items=arm3_items,
            generation_seed_arms_2_3=GEN_SEED,
            base_seed_existing=BASE_SEED,
            bootstrap_n=BOOT_N,
            bootstrap_seed=BOOT_SEED,
        )
        with open(meta_path, "w") as f:
            json.dump(precommit_doc, f, indent=2)
        print(f"[PRE-COMMIT WRITTEN] {meta_path}")

    # union of items needing a NEW seed-101 run (dedup: Arm2/Arm3 share the
    # identical mechanism -- same prompt, same flags, same seed -- so an item
    # selected by both only needs ONE run, per the Task-28 determinism gate)
    need_run = sorted(set(accepted) | set(arm3_items))
    print(f"[INFO] unique items needing a new seed-{GEN_SEED} run: "
          f"{len(need_run)} (accepted={len(accepted)}, random={len(arm3_items)}, "
          f"overlap={len(set(accepted) & set(arm3_items))})")

    state = _load_state(runs_tsv)
    for item in need_run:
        if item in state and state[item]["status"] == "ok" and \
                _renders_ok(os.path.join(ROOT, state[item]["run_dir"])):
            print(f"  item {item:2}: skip (ok)")
            continue
        print(f"  item {item:2}: running seed {GEN_SEED} ...", flush=True)
        row = run_one(item, GEN_SEED, log_dir)
        _append(runs_tsv, row)
        state[item] = row
        print(f"    -> {row['status']}  {row['run_dir']}  {row['wall_s']}s")

    failures = [v for v in state.values() if v["status"] != "ok"]
    if failures:
        print("\n[FAILURES]")
        for v in failures:
            print(f"  item {v['item']}: {v['status']}")

    # ---- score every ok new run ----
    device = "cuda"
    model, proc = load_clip(device)
    from PIL import Image
    new_scores = {}
    for item in need_run:
        v = state.get(item)
        if not v or v["status"] != "ok":
            continue
        rd = os.path.join(ROOT, v["run_dir"], "renders")
        vps = sorted(os.path.join(rd, f) for f in os.listdir(rd)
                     if f.lower().endswith(".png"))[:6]
        views = [Image.open(p).convert("RGB") for p in vps]
        ci = clip_scores(model, proc, views, [S.EN_PROMPTS[item - 1]], device)[0]
        new_scores[item] = ci

    with open(os.path.join(out_dir, "new_scores.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["item", "seed", "clip_intent", "run_dir"])
        w.writeheader()
        for item in need_run:
            v = state.get(item, {})
            w.writerow(dict(item=item, seed=GEN_SEED,
                            clip_intent=round(new_scores[item], 6) if item in new_scores else "",
                            run_dir=v.get("run_dir", "")))

    missing = [it for it in need_run if it not in new_scores]
    if missing:
        print(f"\n[ABORT-ANALYSIS] missing scores for items {missing} -- cannot complete "
              f"stats for arms depending on them until these runs succeed.")

    # ---- pull cond3/cond4 existing scores ----
    cond_scores = load_cond_scores()

    def cond3(item):
        return cond_scores[(item, 3)]

    def cond4(item):
        return cond_scores[(item, 4)]

    # ---- Arm 1: existing, extracted only ----
    arm1 = arm_stats([cond4(it) for it in rejected], [cond3(it) for it in rejected])

    # ---- Arm 2: accepted items, resampled anyway ----
    arm2_items = [it for it in accepted if it in new_scores]
    arm2 = arm_stats([new_scores[it] for it in arm2_items], [cond3(it) for it in arm2_items])

    # ---- Arm 3: random gate ----
    arm3_items_ok = [it for it in arm3_items if it in new_scores]
    arm3 = arm_stats([new_scores[it] for it in arm3_items_ok], [cond3(it) for it in arm3_items_ok])

    # ---- (a) Arm1 vs Arm3 ----
    diff_1_3 = arm1["mean_delta"] - arm3["mean_delta"]
    ci_1_3 = bootstrap_ci_two_sample_mean_diff(arm1["deltas"], arm3["deltas"])
    mwu_1_3 = mann_whitney_u(arm1["deltas"], arm3["deltas"])

    # ---- (c) pooled correlation: original cond3 clip_intent vs delta, Arms 2+3 ----
    pooled_orig = arm2["orig_vals"] + arm3["orig_vals"]
    pooled_delta = arm2["deltas"] + arm3["deltas"]
    pear = pearson_r(pooled_orig, pooled_delta)
    spear = spearman_r(pooled_orig, pooled_delta)
    pear_ci = boot_ci_r(pooled_orig, pooled_delta, "pearson", n=BOOT_N, seed=BOOT_SEED)
    spear_ci = boot_ci_r(pooled_orig, pooled_delta, "spearman", n=BOOT_N, seed=BOOT_SEED)

    report = dict(
        precommit_file=os.path.relpath(meta_path, ROOT),
        arm1_inspector_selected=arm1,
        arm2_accepted_resampled_anyway=arm2,
        arm3_random_gate=arm3,
        comparison_a_arm1_vs_arm3=dict(
            arm1_mean_delta=arm1["mean_delta"], arm3_mean_delta=arm3["mean_delta"],
            difference=round(diff_1_3, 6), unpaired_boot_ci95_diff=[round(ci_1_3[0], 6), round(ci_1_3[1], 6)],
            mann_whitney=mwu_1_3,
        ),
        comparison_b_arm2_summary=dict(
            mean_delta=arm2["mean_delta"], n_improved=arm2["n_improved"],
            n=arm2["n"], wilcoxon_p_exact=arm2["wilcoxon_p_exact"],
        ),
        comparison_c_regression_to_mean=dict(
            pooled_n=len(pooled_orig), pearson_r=round(pear, 4), pearson_ci95=[round(x, 4) for x in pear_ci],
            spearman_r=round(spear, 4), spearman_ci95=[round(x, 4) for x in spear_ci],
        ),
    )
    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=2)

    # ---- console ----
    print("\n" + "=" * 70)
    print("HEADLINE")
    print("=" * 70)
    headline_gap = arm1["mean_delta"] - arm3["mean_delta"]
    if headline_gap <= 0 or (ci_1_3[0] <= 0 <= ci_1_3[1]):
        print("The inspector shows NO clear advantage over the random gate on this "
              "sample (see comparison a).")
    for name, a in [("ARM 1 (inspector-selected)", arm1),
                    ("ARM 2 (accepted, resampled anyway)", arm2),
                    ("ARM 3 (random gate)", arm3)]:
        print(f"\n{name}: n={a['n']} mean_delta={a['mean_delta']} sd={a['sd_delta']} "
              f"improved={a['n_improved']} worsened={a['n_worsened']} tied={a['n_tied']} "
              f"wilcoxon_p_exact={a['wilcoxon_p_exact']} boot_ci95={a['boot_ci95']}")
    print(f"\n(a) Arm1 - Arm3 mean_delta difference = {round(diff_1_3, 6)}, "
          f"unpaired boot 95% CI = {[round(x, 6) for x in ci_1_3]}, "
          f"Mann-Whitney U={mwu_1_3['U']} p_normal={mwu_1_3['p_normal']}")
    print(f"(b) Arm2 mean_delta={arm2['mean_delta']} ({arm2['n_improved']}/{arm2['n']} improved) "
          f"vs Arm1 mean_delta={arm1['mean_delta']} ({arm1['n_improved']}/{arm1['n']} improved)")
    print(f"(c) pooled (Arms 2+3, n={len(pooled_orig)}) pearson r(orig, delta) = "
          f"{round(pear, 4)} CI95={[round(x, 4) for x in pear_ci]}; "
          f"spearman = {round(spear, 4)} CI95={[round(x, 4) for x in spear_ci]}")
    print(f"\n[resampling_control] wrote {out_dir}/{{runs.tsv,new_scores.csv,report.json,"
          f"meta_precommit.json,logs/}}")


if __name__ == "__main__":
    main()

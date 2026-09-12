"""TASK 34 -- expand the SD-Turbo seed noise floor (supervisor item D1).

Task 28 Part A measured the noise floor on 5 EN held-out items x 4 seeds
(42 + 101/202/303) = 0.0556. That figure is now the denominator for every
effect-size claim in the thesis (verifier-loop retraction, threshold-sweep
conclusion). This task expands it to ALL 20 EN held-out items x 6 seeds
(42 + 101/202/303/404/505) at condition 3 (refiner + sparse-cond).

Reuse, no re-run:
  * seed 42            -- cached clip_intent from the main ablation
                           (results/eval/metrics/20260901-105021/scores_corrected.csv)
  * items {1,5,9,14,18} x seeds {101,202,303} -- Task 28's own runs
                           (results/eval/seed_variance/20260906-204252/runs.tsv)

New runs: 20 items x {101,202,303,404,505} minus the 15 reused Task-28 cells
= 100 - 15 = 85 new pipeline invocations via scripts/run_baseline.py
(--use-refiner --use-sparse-cond --backbone triposr), ~110s each, ~2.6h total.

Resumable: <out_dir>/runs.tsv appended after every run; 'ok' rows (with
verified renders) are skipped on re-invocation. Safe to kill and restart.

    envs/eval_metrics/bin/python scripts/eval/noise_floor_expansion.py
"""

import csv
import datetime as _dt
import json
import os
import re
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "eval"))
import final_ablation_sweep as S                      # noqa: E402
from compute_metrics import load_clip, clip_scores, CLIP_W, CLIP_PATH  # noqa: E402

RUN_BASELINE = os.path.join(ROOT, "scripts", "run_baseline.py")
MAIN_SCORES = os.path.join(ROOT, "results", "eval", "metrics", "20260901-105021",
                           "scores_corrected.csv")
TASK28_DIR = os.path.join(ROOT, "results", "eval", "seed_variance", "20260906-204252")
OUT_ROOT = os.path.join(ROOT, "results", "eval", "noise_floor_expansion")

ITEMS = list(range(1, 21))
BASE_SEED = 42
NEW_SEEDS = [101, 202, 303, 404, 505]
ALL_SEEDS = [BASE_SEED] + NEW_SEEDS
REUSE_ITEMS = [1, 5, 9, 14, 18]
REUSE_SEEDS = [101, 202, 303]

OLD_NOISE_FLOOR = 0.0556  # Task 28, n=5 items x 4 seeds

EFFECT_SIZES = {
    "cond3-cond1": -0.0607,
    "cond4-cond3": 0.0213,
    "threshold_sweep_dev_spread": 0.0169,
    "hunyuan_clip_object_gap": 0.0825,
}

PRECOMMIT = (
    "The expanded noise floor will be reported as-is and will replace 0.0556 "
    "as the reference figure wherever it is used. If it is materially lower, "
    "claims previously weakened or retracted against 0.0556 will be "
    "re-examined against the new figure. If it is higher, more claims "
    "weaken. No selective use of whichever figure suits a given claim: one "
    "noise floor, applied everywhere."
)


def _commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                       text=True).strip()
    except Exception:
        return None


def _load_state(tsv):
    st = {}
    if os.path.isfile(tsv):
        with open(tsv) as f:
            r = csv.DictReader(f)
            for row in r:
                st[(int(row["item"]), int(row["seed"]))] = row
    return st


def _append(tsv, row):
    new = not os.path.isfile(tsv)
    with open(tsv, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["item", "seed", "status", "run_dir", "wall_s", "source"])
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
                    run_dir=os.path.relpath(run_dir, ROOT), wall_s=round(dt, 1),
                    source="new")
    reason = f"rc={p.returncode} run_dir={run_dir or 'UNPARSED'}"
    for ln in reversed((p.stderr or p.stdout).strip().splitlines()):
        if "Traceback" in ln or "Error" in ln or "SystemExit" in ln or "ABORT" in ln:
            reason += " | " + ln.strip()[:200]
            break
    return dict(item=item, seed=seed, status=f"FAIL {reason}",
                run_dir=os.path.relpath(run_dir, ROOT) if run_dir else "",
                wall_s=round(dt, 1), source="new")


def seed42_clip_intent():
    idx = {p: i + 1 for i, p in enumerate(S.EN_PROMPTS)}
    out = {}
    with open(MAIN_SCORES) as f:
        for row in csv.DictReader(f):
            if row["group"] == "EN" and row["condition"] == "3":
                out[idx[row["prompt"]]] = float(row["clip_intent"])
    return out


def _reused_task28_rows():
    rows = []
    with open(os.path.join(TASK28_DIR, "runs.tsv")) as f:
        for row in csv.DictReader(f):
            item, seed = int(row["item"]), int(row["seed"])
            if item in REUSE_ITEMS and seed in REUSE_SEEDS and row["status"] == "ok":
                rows.append(dict(item=item, seed=seed, status="ok",
                                 run_dir=row["run_dir"], wall_s=row["wall_s"],
                                 source="task28_reuse"))
    return rows


def bootstrap_ci(values, statistic, n_resamples=10000, seed=42):
    import numpy as np
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    boots = np.empty(n_resamples)
    for i in range(n_resamples):
        idx = rng.integers(0, n, n)
        boots[i] = statistic(arr[idx])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(lo), float(hi)


def pearson(x, y):
    import numpy as np
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    return float(np.corrcoef(x, y)[0, 1])


def spearman(x, y):
    import numpy as np
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


def bootstrap_corr_ci(x, y, corr_fn, n_resamples=10000, seed=42):
    import numpy as np
    rng = np.random.default_rng(seed)
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    n = len(x)
    boots = np.empty(n_resamples)
    for i in range(n_resamples):
        idx = rng.integers(0, n, n)
        boots[i] = corr_fn(x[idx], y[idx])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(lo), float(hi)


def main():
    ts = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = os.path.join(OUT_ROOT, ts)
    log_dir = os.path.join(out_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    runs_tsv = os.path.join(out_dir, "runs.tsv")

    target_cells = len(ITEMS) * len(NEW_SEEDS)  # 100 cells across the 5 non-42 seeds

    prior = sorted(d for d in os.listdir(OUT_ROOT)
                   if os.path.isdir(os.path.join(OUT_ROOT, d))) if os.path.isdir(OUT_ROOT) else []
    for d in reversed(prior):
        cand = os.path.join(OUT_ROOT, d, "runs.tsv")
        if os.path.isfile(cand):
            st = _load_state(cand)
            if sum(1 for v in st.values() if v["status"] == "ok") < target_cells:
                out_dir = os.path.join(OUT_ROOT, d)
                log_dir = os.path.join(out_dir, "logs")
                os.makedirs(log_dir, exist_ok=True)
                runs_tsv = cand
                ts = d
            break

    precommit_path = os.path.join(out_dir, "precommit.json")
    if not os.path.isfile(precommit_path):
        with open(precommit_path, "w") as f:
            json.dump(dict(task="TASK 34 -- expand the seed noise floor (supervisor item D1)",
                           precommitment=PRECOMMIT,
                           written_before_any_run=_dt.datetime.now().isoformat(timespec="seconds"),
                           commit=_commit()), f, indent=2)
        print(f"[noise_floor_expansion] pre-commitment written to {precommit_path}")

    state = _load_state(runs_tsv)

    # seed the reused Task-28 rows into this run's own runs.tsv (idempotent)
    for row in _reused_task28_rows():
        k = (row["item"], row["seed"])
        if k not in state:
            _append(runs_tsv, row)
            state[k] = row

    n_reused = sum(1 for v in state.values() if v.get("source") == "task28_reuse")
    n_needed_new = target_cells - n_reused
    print(f"[noise_floor_expansion] out_dir={out_dir}")
    print(f"[noise_floor_expansion] items={ITEMS} seeds(non-42)={NEW_SEEDS}")
    print(f"[noise_floor_expansion] cells across non-42 seeds: {target_cells} "
          f"(reused from Task 28: {n_reused}, new runs required: {n_needed_new})")
    already_ok = sum(1 for v in state.values() if v["status"] == "ok")
    print(f"[noise_floor_expansion] already ok in this out_dir: {already_ok} / {target_cells}")

    # ---- runs ----
    n_run_this_invocation = 0
    for item in ITEMS:
        for seed in NEW_SEEDS:
            k = (item, seed)
            if k in state and state[k]["status"] == "ok" and \
                    _renders_ok(os.path.join(ROOT, state[k]["run_dir"])):
                continue
            print(f"  item {item:2} seed {seed}: running ...", flush=True)
            row = run_one(item, seed, log_dir)
            _append(runs_tsv, row)
            state[k] = row
            n_run_this_invocation += 1
            print(f"    -> {row['status']}  {row['run_dir']}  {row['wall_s']}s")

    print(f"[noise_floor_expansion] ran {n_run_this_invocation} new pipeline "
          f"invocations this call (85 expected total across the whole task, "
          f"split over however many invocations it took to complete).")

    # ---- score ----
    device = "cuda"
    model, proc = load_clip(device)
    s42 = seed42_clip_intent()

    rows = []
    for item in ITEMS:
        rows.append(dict(item=item, seed=BASE_SEED,
                         clip_intent=round(s42[item], 6),
                         run_dir="(main ablation 20260901-105021)", source="seed42_existing"))
        for seed in NEW_SEEDS:
            k = (item, seed)
            v = state.get(k)
            if not v or v["status"] != "ok":
                rows.append(dict(item=item, seed=seed, clip_intent="",
                                 run_dir=v["run_dir"] if v else "",
                                 source=v["status"] if v else "missing"))
                continue
            rd = os.path.join(ROOT, v["run_dir"], "renders")
            from PIL import Image
            vps = sorted(os.path.join(rd, f) for f in os.listdir(rd)
                         if f.lower().endswith(".png"))[:6]
            views = [Image.open(p).convert("RGB") for p in vps]
            ci = clip_scores(model, proc, views, [S.EN_PROMPTS[item - 1]], device)[0]
            rows.append(dict(item=item, seed=seed, clip_intent=round(ci, 6),
                             run_dir=v["run_dir"], source=v.get("source", "new")))

    with open(os.path.join(out_dir, "scores.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["item", "seed", "clip_intent", "run_dir", "source"])
        w.writeheader()
        for r in rows:
            w.writerow(r)

    failures = [{k: v[k] for k in ("item", "seed", "status", "run_dir")}
                for v in state.values() if v["status"] != "ok"]
    if failures:
        with open(os.path.join(out_dir, "meta.json"), "w") as f:
            json.dump(dict(status="INCOMPLETE -- failures present, no stats computed",
                           precommitment=PRECOMMIT, failures=failures), f, indent=2)
        print("\nFAILURES -- stopping before stats (fix / retry then re-invoke):")
        for x in failures:
            print(f"  item {x['item']} seed {x['seed']}: {x['status']}")
        return

    n_complete = sum(1 for item in ITEMS
                     if all(r["clip_intent"] != "" for r in rows if r["item"] == item))
    if n_complete < 20:
        print(f"\n[noise_floor_expansion] {n_complete}/20 items have all 6 seeds scored; "
              f"re-invoke to finish the rest before computing stats.")
        return

    # ---- stats (all 20 items complete) ----
    import numpy as np
    import statistics as st

    per_item = {}
    for item in ITEMS:
        vals = [r["clip_intent"] for r in rows if r["item"] == item]
        per_item[item] = dict(
            n=len(vals), values=vals,
            sd_ddof1=round(st.stdev(vals), 6),
            rng=round(max(vals) - min(vals), 6),
            mean=round(st.mean(vals), 6))

    sds = [per_item[i]["sd_ddof1"] for i in ITEMS]
    means = [per_item[i]["mean"] for i in ITEMS]
    new_noise_floor = round(sum(sds) / len(sds), 6)

    ci_lo, ci_hi = bootstrap_ci(sds, np.mean, n_resamples=10000, seed=42)
    old_in_ci = ci_lo <= OLD_NOISE_FLOOR <= ci_hi

    ranked = sorted(ITEMS, key=lambda i: per_item[i]["sd_ddof1"])
    lowest5 = ranked[:5]
    highest5 = ranked[-5:][::-1]
    item14_sd = per_item[14]["sd_ddof1"]

    r_pearson = pearson(sds, means)
    r_spearman = spearman(sds, means)
    p_lo, p_hi = bootstrap_corr_ci(sds, means, lambda x, y: float(np.corrcoef(x, y)[0, 1]),
                                   n_resamples=10000, seed=42)

    def _spearman_arr(x, y):
        rx = np.argsort(np.argsort(x)).astype(float)
        ry = np.argsort(np.argsort(y)).astype(float)
        return float(np.corrcoef(rx, ry)[0, 1])
    s_lo, s_hi = bootstrap_corr_ci(sds, means, _spearman_arr, n_resamples=10000, seed=42)

    effect_vs_floor = {}
    for name, val in EFFECT_SIZES.items():
        effect_vs_floor[name] = dict(
            value=val,
            ratio_to_old_floor=round(val / OLD_NOISE_FLOOR, 4),
            ratio_to_new_floor=round(val / new_noise_floor, 4),
            abs_exceeds_old_floor=abs(val) > OLD_NOISE_FLOOR,
            abs_exceeds_new_floor=abs(val) > new_noise_floor,
        )

    summary = dict(
        n_items=20, n_seeds=6, new_noise_floor=new_noise_floor,
        bootstrap_ci_95=[round(ci_lo, 6), round(ci_hi, 6)],
        old_noise_floor=OLD_NOISE_FLOOR, old_in_new_ci=old_in_ci,
        per_item=per_item,
        lowest5_sd=[dict(item=i, sd=per_item[i]["sd_ddof1"], prompt=S.EN_PROMPTS[i - 1])
                    for i in lowest5],
        highest5_sd=[dict(item=i, sd=per_item[i]["sd_ddof1"], prompt=S.EN_PROMPTS[i - 1])
                     for i in highest5],
        item14_sd_task28=0.1439, item14_sd_task34=item14_sd,
        item14_still_outlier=item14_sd >= per_item[highest5[-1]]["sd_ddof1"],
        corr_sd_vs_mean=dict(
            pearson_r=round(r_pearson, 4), pearson_ci_95=[round(p_lo, 4), round(p_hi, 4)],
            spearman_r=round(r_spearman, 4), spearman_ci_95=[round(s_lo, 4), round(s_hi, 4)]),
        effect_sizes_vs_noise_floor=effect_vs_floor,
    )

    meta = dict(
        task="TASK 34 -- expand the seed noise floor (supervisor item D1)",
        precommitment=PRECOMMIT,
        generated=_dt.datetime.now().isoformat(timespec="seconds"),
        commit=_commit(),
        items=ITEMS, seeds=ALL_SEEDS,
        reuse=dict(seed42="cached from results/eval/metrics/20260901-105021/scores_corrected.csv",
                   task28_items=REUSE_ITEMS, task28_seeds=REUSE_SEEDS,
                   task28_dir=os.path.relpath(TASK28_DIR, ROOT)),
        condition="3 = --use-refiner --use-sparse-cond (backbone triposr)",
        scoring=dict(reused="compute_metrics.load_clip / clip_scores / CLIP_W",
                     clip_model_dir=CLIP_PATH, formula=f"{CLIP_W}*max(0,cos), mean over 6 views",
                     ref="S.EN_PROMPTS[item-1]"),
        summary=summary,
    )
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    # ---- console report ----
    print("\n=== TASK 34: per-item clip_intent across 6 seeds ===")
    hdr = f"{'item':>4} {'prompt':42} " + "".join(f"{s:>9}" for s in ALL_SEEDS)
    print(hdr + f"{'sd':>10}{'range':>9}")
    for item in ITEMS:
        cells = {r["seed"]: r["clip_intent"] for r in rows if r["item"] == item}
        pi = per_item[item]
        line = f"{item:>4} {S.EN_PROMPTS[item-1][:42]:42} "
        for s in ALL_SEEDS:
            line += f"{cells[s]:>9.4f}"
        print(line + f"{pi['sd_ddof1']:>10.5f}{pi['rng']:>9.5f}")

    print(f"\n[2] NEW NOISE FLOOR (mean within-item sd, n=20 items x 6 seeds): "
          f"{new_noise_floor}")
    print(f"    bootstrap 95% CI (10000 resamples, seed=42): [{ci_lo:.6f}, {ci_hi:.6f}]")
    print(f"\n[3] OLD figure (Task 28, n=5 items x 4 seeds): {OLD_NOISE_FLOOR}")
    print(f"    old figure falls inside new CI: {old_in_ci}")
    print(f"\n[4] 5 lowest-sd items: {summary['lowest5_sd']}")
    print(f"    5 highest-sd items: {summary['highest5_sd']}")
    print(f"    item 14 sd: Task-28(4 seeds)={0.1439}  Task-34(6 seeds)={item14_sd}  "
          f"still in top-5 highest: {item14_sd in [per_item[i]['sd_ddof1'] for i in highest5]}")
    print(f"\n[5] per-item sd vs per-item mean clip_intent:")
    print(f"    Pearson  r={r_pearson:.4f}  95% CI=[{p_lo:.4f}, {p_hi:.4f}]")
    print(f"    Spearman r={r_spearman:.4f}  95% CI=[{s_lo:.4f}, {s_hi:.4f}]")
    print(f"\n[6] effect sizes vs old ({OLD_NOISE_FLOOR}) and new ({new_noise_floor}) noise floor:")
    for name, d in effect_vs_floor.items():
        print(f"    {name:32} value={d['value']:+.4f}  "
              f"ratio/old={d['ratio_to_old_floor']:+.3f}  ratio/new={d['ratio_to_new_floor']:+.3f}  "
              f"|value|>old={d['abs_exceeds_old_floor']}  |value|>new={d['abs_exceeds_new_floor']}")

    print(f"\n[noise_floor_expansion] wrote {out_dir}/{{runs.tsv,scores.csv,meta.json,logs/}}")


if __name__ == "__main__":
    main()

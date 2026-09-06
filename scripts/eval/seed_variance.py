"""TASK 28 Part A -- SD-Turbo seed variance at condition 3 (refiner + sparse-cond).

5 EN held-out items x seeds {101, 202, 303} = 15 NEW runs of the frozen
pipeline via scripts/run_baseline.py (NOT edited -- invoked by CLI). Seed 42's
existing runs are the 4th sample; not re-run.

Scoring reuses scripts/eval/compute_metrics.py's load_clip / clip_scores /
CLIP_W verbatim (same model dir, same 2.5*max(0,cos), same mean-over-6-views,
ref_intent = S.EN_PROMPTS[item-1]). compute_metrics.py is NOT modified.

Resumable: results/eval/seed_variance/<ts>/runs.tsv is appended after each run;
rows already 'ok' are skipped on re-invocation. Per-run stdout -> logs/.

    envs/eval_metrics/bin/python scripts/eval/seed_variance.py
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
OUT_ROOT = os.path.join(ROOT, "results", "eval", "seed_variance")

ITEMS = [1, 5, 9, 14, 18]          # A1 -- see report / meta for the selection rule
SEEDS = [101, 202, 303]
BASE_SEED = 42

PRECOMMIT = (
    "Whatever these experiments return will be reported as-is. No re-runs to "
    "chase a preferred outcome, no averaging over repeated attempts, no post-hoc "
    "exclusion of items. If the result weakens a thesis claim, the claim is "
    "weakened."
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
        m = re.search(r"RENDERS DIR:\s*(\S+)", p.stdout)   # this is <run_dir>/renders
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


def seed42_clip_intent():
    """cond-3 EN clip_intent at seed 42, from the main ablation (Task 14 corrected)."""
    idx = {p: i + 1 for i, p in enumerate(S.EN_PROMPTS)}
    out = {}
    with open(MAIN_SCORES) as f:
        for row in csv.DictReader(f):
            if row["group"] == "EN" and row["condition"] == "3":
                out[idx[row["prompt"]]] = float(row["clip_intent"])
    return out


def main():
    ts = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = os.path.join(OUT_ROOT, ts)
    log_dir = os.path.join(out_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    runs_tsv = os.path.join(out_dir, "runs.tsv")

    # resume: reuse the newest incomplete dir if present
    prior = sorted(d for d in os.listdir(OUT_ROOT)
                   if os.path.isdir(os.path.join(OUT_ROOT, d))) if os.path.isdir(OUT_ROOT) else []
    for d in reversed(prior):
        cand = os.path.join(OUT_ROOT, d, "runs.tsv")
        if os.path.isfile(cand):
            st = _load_state(cand)
            if sum(1 for v in st.values() if v["status"] == "ok") < len(ITEMS) * len(SEEDS):
                out_dir = os.path.join(OUT_ROOT, d)
                log_dir = os.path.join(out_dir, "logs")
                os.makedirs(log_dir, exist_ok=True)
                runs_tsv = cand
                ts = d
            break

    state = _load_state(runs_tsv)
    print(f"[seed_variance] out_dir={out_dir}")
    print(f"[seed_variance] items={ITEMS} seeds={SEEDS}")

    # ---- A2: runs ----
    for item in ITEMS:
        for seed in SEEDS:
            k = (item, seed)
            if k in state and state[k]["status"] == "ok" and \
                    _renders_ok(os.path.join(ROOT, state[k]["run_dir"])):
                print(f"  item {item:2} seed {seed}: skip (ok)")
                continue
            print(f"  item {item:2} seed {seed}: running ...", flush=True)
            row = run_one(item, seed, log_dir)
            _append(runs_tsv, row)
            state[k] = row
            print(f"    -> {row['status']}  {row['run_dir']}  {row['wall_s']}s")

    # ---- A3: score ----
    device = "cuda"
    model, proc = load_clip(device)
    s42 = seed42_clip_intent()

    rows = []
    for item in ITEMS:
        rows.append(dict(item=item, seed=BASE_SEED,
                         clip_intent=round(s42[item], 6),
                         run_dir="(main ablation 20260901-105021)", source="seed42_existing"))
        for seed in SEEDS:
            k = (item, seed)
            v = state.get(k)
            if not v or v["status"] != "ok":
                rows.append(dict(item=item, seed=seed, clip_intent="",
                                 run_dir=v["run_dir"] if v else "", source=v["status"] if v else "missing"))
                continue
            rd = os.path.join(ROOT, v["run_dir"], "renders")
            from PIL import Image
            vps = sorted(os.path.join(rd, f) for f in os.listdir(rd)
                         if f.lower().endswith(".png"))[:6]
            views = [Image.open(p).convert("RGB") for p in vps]
            ci = clip_scores(model, proc, views, [S.EN_PROMPTS[item - 1]], device)[0]
            rows.append(dict(item=item, seed=seed, clip_intent=round(ci, 6),
                             run_dir=v["run_dir"], source="new"))

    with open(os.path.join(out_dir, "scores.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["item", "seed", "clip_intent", "run_dir", "source"])
        w.writeheader()
        for r in rows:
            w.writerow(r)

    # ---- summary stats ----
    import statistics as st
    per_item = {}
    for item in ITEMS:
        vals = [r["clip_intent"] for r in rows if r["item"] == item and r["clip_intent"] != ""]
        if len(vals) >= 2:
            per_item[item] = dict(
                n=len(vals), values=vals,
                sd_ddof1=round(st.stdev(vals), 6),
                rng=round(max(vals) - min(vals), 6),
                mean=round(st.mean(vals), 6))
        else:
            per_item[item] = dict(n=len(vals), values=vals, sd_ddof1=None, rng=None, mean=None)
    complete_sds = [v["sd_ddof1"] for v in per_item.values() if v["sd_ddof1"] is not None]
    summary = dict(
        per_item=per_item,
        mean_within_item_sd=round(sum(complete_sds) / len(complete_sds), 6) if complete_sds else None,
        max_within_item_sd=round(max(complete_sds), 6) if complete_sds else None,
        n_items_complete=len(complete_sds),
    )

    failures = [{k: v[k] for k in ("item", "seed", "status", "run_dir")}
                for v in state.values() if v["status"] != "ok"]

    meta = dict(
        task="TASK 28 Part A -- SD-Turbo seed variance at condition 3",
        precommitment=PRECOMMIT,
        generated=_dt.datetime.now().isoformat(timespec="seconds"),
        commit=_commit(),
        items=ITEMS, seeds_new=SEEDS, seed_existing=BASE_SEED,
        condition="3 = --use-refiner --use-sparse-cond (backbone triposr)",
        a0_gate=dict(
            flag="--seed (scripts/run_baseline.py, type=int default=42; CLI-reachable, file not edited)",
            consumed_stage2_sdturbo=("run_baseline.py passes --seed to pipeline/t2i/generate.py:74 "
                                     "-> torch.Generator('cuda').manual_seed(seed) for SD-Turbo noise"),
            stage1_refiner="NOT seed-dependent (Qwen3 greedy: do_sample=False; no seed passed)",
            stage4_triposr="NOT seed-dependent (feed-forward LRM; run_triposr() ignores args.seed; "
                           "the manual_seed in i23d/generate.py:153 is inside run_hunyuan3d only)",
            conclusion="at condition 3 / backbone triposr the ONLY seed-dependent stage is stage 2 SD-Turbo",
        ),
        scoring=dict(reused="compute_metrics.load_clip / clip_scores / CLIP_W",
                     clip_model_dir=CLIP_PATH, formula=f"{CLIP_W}*max(0,cos), mean over 6 views",
                     ref="S.EN_PROMPTS[item-1]"),
        summary=summary,
        failures=failures,
    )
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    # ---- console ----
    print("\n=== PART A: clip_intent by seed ===")
    hdr = f"{'item':>4} {'prompt':40} " + "".join(f"{s:>10}" for s in [BASE_SEED] + SEEDS)
    print(hdr + f"{'sd(ddof1)':>12}{'range':>10}")
    for item in ITEMS:
        cells = {r["seed"]: r["clip_intent"] for r in rows if r["item"] == item}
        pi = per_item[item]
        line = f"{item:>4} {S.EN_PROMPTS[item-1][:40]:40} "
        for s in [BASE_SEED] + SEEDS:
            c = cells.get(s, "")
            cell = f"{c:.4f}" if isinstance(c, float) else str(c)
            line += f"{cell:>10}"
        sd_s = f"{pi['sd_ddof1']:.5f}" if pi["sd_ddof1"] is not None else "NA"
        rng_s = f"{pi['rng']:.5f}" if pi["rng"] is not None else "NA"
        print(line + f"{sd_s:>12}{rng_s:>10}")
    print(f"\nmean within-item sd (ddof1) over {summary['n_items_complete']} complete items: "
          f"{summary['mean_within_item_sd']}")
    print(f"max within-item sd: {summary['max_within_item_sd']}")
    if failures:
        print("\nFAILURES:")
        for x in failures:
            print(f"  item {x['item']} seed {x['seed']}: {x['status']}")
    else:
        print("\nno failures.")
    print(f"\n[seed_variance] wrote {out_dir}/{{runs.tsv,scores.csv,meta.json,logs/}}")


if __name__ == "__main__":
    main()

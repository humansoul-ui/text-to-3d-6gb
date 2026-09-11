"""TASK 32 -- sparse-conditioning threshold sweep (supervisor item C1).

WHY (verbatim framing from the task): the thesis claims "training-free
transfer of masked cross-attention conditioning fails". That threshold (0.1)
was picked once in Week 4 and never tuned, and kept_token_fraction correlates
POSITIVELY with clip_intent (r=+0.6725, Task 15/16) while T=0.1 discards
~68% of tokens. A lower threshold might do better -- if so, finding 3 is a
hyperparameter failure, not a transfer failure.

PLUMBING NOTE (the only pipeline change this task makes): _build_sparse_cond_mask
(pipeline/i23d/generate.py) already accepted a `threshold` parameter but no
caller ever exposed it -- every invocation used the hardcoded default 0.1.
Added `--sparse-cond-threshold` (default 0.1, so omitting it reproduces the
exact prior behaviour) to pipeline/i23d/generate.py and scripts/run_baseline.py,
threaded straight through to the EXISTING parameter. The mask-building
function's own body is untouched. Also fixed a latent bug surfaced by this:
the "[SPARSE-COND] on: threshold=0.1" print line was a hardcoded literal, not
the actual value used -- harmless while every run really was 0.1, but would
have silently mis-logged this entire sweep. Fixed to print the real value.

Dev set: GROUP_B from scripts/eval/patch11_fa_en_sweep.py -- the natural
correct-English equivalents of the 12 Week-3 Persian development prompts
(refiner_prompts_fa.txt). This is the only EN form of the Week-3 dev set that
exists on disk (confirmed by reading patch11_fa_en_sweep.py directly).

    envs/eval_metrics/bin/python scripts/eval/threshold_sweep.py
"""

import csv
import datetime as _dt
import json
import os
import re
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "eval"))
import final_ablation_sweep as S                                       # noqa: E402
from patch11_fa_en_sweep import GROUP_B as DEV_PROMPTS_EN               # noqa: E402
from compute_metrics import load_clip, clip_scores, CLIP_W, CLIP_PATH  # noqa: E402
from paired_stats import (wilcoxon_signed_rank, sign_test, cohens_d_paired,  # noqa: E402
                          boot_ci_mean_diff)

RUN_BASELINE = os.path.join(ROOT, "scripts", "run_baseline.py")
MAIN_SCORES = os.path.join(ROOT, "results", "eval", "metrics", "20260901-105021",
                          "scores_corrected.csv")
OUT_ROOT = os.path.join(ROOT, "results", "eval", "threshold_sweep")

GRID = [0.0, 0.02, 0.05, 0.1, 0.2, 0.4]
SEED = 42
BOOT_N = 10000
BOOT_SEED = 42
NOISE_FLOOR = 0.0556  # Task 28 Part A: mean within-item seed sd at condition 3

ITEM14_EN_PROMPT = S.EN_PROMPTS[13]  # held-out item 14, "a green three-seat fabric sofa"
ITEM14_T01_KEPT_FRACTION = 0.001     # geom_corr_task15.json c3_rows[item=14], cited in the task

PRECOMMIT = (
    "This sweep runs on the DEVELOPMENT set only. Whichever threshold performs "
    "best on dev will be selected, and that single pre-selected value will then be "
    "run once on the held-out set. The held-out result is the reported result, "
    "whatever it shows. We will not sweep on held-out, will not select a threshold "
    "after seeing held-out scores, and will not re-run to chase an outcome. If the "
    "swept threshold beats 0.1 on held-out, finding 3 is rewritten as a "
    "hyperparameter failure rather than a transfer failure. If it does not, finding "
    "3 stands as written."
)
SELECTION_RULE = "single scalar: highest mean clip_intent on the 12-item dev set"
TIEBREAK_RULE = "on a tie, prefer the threshold closer to the current 0.1, to avoid rewarding noise"


def _commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return None


def _renders_ok(run_dir):
    rd = os.path.join(run_dir, "renders")
    return os.path.isdir(rd) and sum(
        1 for f in os.listdir(rd) if f.lower().endswith(".png")) >= 6


def _load_state(tsv, keyfn):
    st = {}
    if os.path.isfile(tsv):
        with open(tsv) as f:
            for row in csv.DictReader(f):
                st[keyfn(row)] = row
    return st


def _append(tsv, row, fieldnames):
    new = not os.path.isfile(tsv)
    with open(tsv, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if new:
            w.writeheader()
        w.writerow(row)


def run_one(prompt, threshold, log_dir, tag):
    cmd = ["python3", RUN_BASELINE, "--prompt", prompt,
          "--use-refiner", "--use-sparse-cond",
          "--sparse-cond-threshold", str(threshold), "--seed", str(SEED)]
    t0 = time.time()
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    dt = time.time() - t0
    logf = os.path.join(log_dir, f"{tag}.log")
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

    mesh_ok = p.returncode == 0 and run_dir and _renders_ok(run_dir) and \
        os.path.isfile(os.path.join(run_dir, "mesh.obj"))
    kept = total = ""
    sp = re.search(r"\[SPARSE-COND\] on: threshold=[\d.]+\s+kept (\d+)/(\d+)", p.stdout)
    if sp:
        kept, total = sp.group(1), sp.group(2)

    status = "ok" if mesh_ok else "FAIL"
    reason = ""
    if not mesh_ok:
        reason = f"rc={p.returncode} run_dir={run_dir or 'UNPARSED'}"
        for ln in reversed((p.stderr or p.stdout).strip().splitlines()):
            if "Traceback" in ln or "Error" in ln or "SystemExit" in ln or "ABORT" in ln:
                reason += " | " + ln.strip()[:200]
                break
        status = f"FAIL {reason}"
    return dict(status=status, run_dir=os.path.relpath(run_dir, ROOT) if run_dir else "",
               wall_s=round(dt, 1), kept_tokens=kept, total_tokens=total, mesh_ok=mesh_ok)


def score_run(model, proc, run_dir, ref_prompt, device):
    rd = os.path.join(ROOT, run_dir, "renders")
    from PIL import Image
    vps = sorted(os.path.join(rd, f) for f in os.listdir(rd) if f.lower().endswith(".png"))[:6]
    views = [Image.open(p).convert("RGB") for p in vps]
    return clip_scores(model, proc, views, [ref_prompt], device)[0]


def stage1_dev_sweep(out_dir, meta):
    log_dir = os.path.join(out_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    runs_tsv = os.path.join(out_dir, "runs.tsv")
    fieldnames = ["item", "threshold", "status", "run_dir", "wall_s", "kept_tokens", "total_tokens"]
    state = _load_state(runs_tsv, lambda r: (int(r["item"]), float(r["threshold"])))

    for item in range(1, 13):
        prompt = DEV_PROMPTS_EN[item - 1]
        for t in GRID:
            k = (item, t)
            if k in state and state[k]["status"] == "ok" and \
                    _renders_ok(os.path.join(ROOT, state[k]["run_dir"])):
                print(f"  dev item {item:2} T={t}: skip (ok)")
                continue
            tag = f"dev_item{item:02d}_T{t}"
            print(f"  dev item {item:2} T={t}: running ...", flush=True)
            r = run_one(prompt, t, log_dir, tag)
            row = dict(item=item, threshold=t, status=r["status"], run_dir=r["run_dir"],
                      wall_s=r["wall_s"], kept_tokens=r["kept_tokens"], total_tokens=r["total_tokens"])
            _append(runs_tsv, row, fieldnames)
            state[k] = row
            print(f"    -> {row['status']}  {row['run_dir']}  {row['wall_s']}s  "
                  f"kept={row['kept_tokens']}/{row['total_tokens']}")

    device = "cuda"
    model, proc = load_clip(device)
    dev_rows = []
    for item in range(1, 13):
        prompt = DEV_PROMPTS_EN[item - 1]
        for t in GRID:
            v = state.get((item, t))
            clip_intent = ""
            ktf = ""
            if v and v["status"] == "ok":
                clip_intent = round(score_run(model, proc, v["run_dir"], prompt, device), 6)
                if v["kept_tokens"] and v["total_tokens"]:
                    ktf = round(int(v["kept_tokens"]) / int(v["total_tokens"]), 6)
            dev_rows.append(dict(item=item, prompt=prompt, threshold=t,
                                 clip_intent=clip_intent, kept_token_fraction=ktf,
                                 mesh_ok=bool(v and v["status"] == "ok"),
                                 wall_s=v["wall_s"] if v else "",
                                 run_dir=v["run_dir"] if v else "", status=v["status"] if v else "missing"))

    with open(os.path.join(out_dir, "dev_scores.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["item", "prompt", "threshold", "clip_intent",
                                          "kept_token_fraction", "mesh_ok", "wall_s",
                                          "run_dir", "status"])
        w.writeheader()
        for r in dev_rows:
            w.writerow(r)

    means = {}
    for t in GRID:
        vals = [r["clip_intent"] for r in dev_rows if r["threshold"] == t and r["clip_intent"] != ""]
        means[t] = round(float(np.mean(vals)), 6) if vals else None

    valid = {t: m for t, m in means.items() if m is not None}
    best_mean = max(valid.values())
    tied = [t for t, m in valid.items() if m == best_mean]
    if len(tied) == 1:
        selected = tied[0]
    else:
        selected = min(tied, key=lambda t: abs(t - 0.1))

    return dev_rows, means, selected, model, proc, device


def stage2_heldout(selected, out_dir, model, proc, device):
    log_dir = os.path.join(out_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    runs_tsv = os.path.join(out_dir, "runs_heldout.tsv")
    fieldnames = ["item", "threshold", "status", "run_dir", "wall_s", "kept_tokens", "total_tokens"]
    state = _load_state(runs_tsv, lambda r: int(r["item"]))

    for item in range(1, 21):
        prompt = S.EN_PROMPTS[item - 1]
        if item in state and state[item]["status"] == "ok" and \
                _renders_ok(os.path.join(ROOT, state[item]["run_dir"])):
            print(f"  heldout item {item:2}: skip (ok)")
            continue
        tag = f"heldout_item{item:02d}_T{selected}"
        print(f"  heldout item {item:2} T={selected}: running ...", flush=True)
        r = run_one(prompt, selected, log_dir, tag)
        row = dict(item=item, threshold=selected, status=r["status"], run_dir=r["run_dir"],
                  wall_s=r["wall_s"], kept_tokens=r["kept_tokens"], total_tokens=r["total_tokens"])
        _append(runs_tsv, row, fieldnames)
        state[item] = row
        print(f"    -> {row['status']}  {row['run_dir']}  {row['wall_s']}s")

    heldout_rows = []
    for item in range(1, 21):
        prompt = S.EN_PROMPTS[item - 1]
        v = state.get(item)
        clip_intent = ""
        ktf = ""
        if v and v["status"] == "ok":
            clip_intent = round(score_run(model, proc, v["run_dir"], prompt, device), 6)
            if v["kept_tokens"] and v["total_tokens"]:
                ktf = round(int(v["kept_tokens"]) / int(v["total_tokens"]), 6)
        heldout_rows.append(dict(item=item, prompt=prompt, threshold=selected,
                                 clip_intent=clip_intent, kept_token_fraction=ktf,
                                 status=v["status"] if v else "missing",
                                 run_dir=v["run_dir"] if v else ""))
    with open(os.path.join(out_dir, "heldout_scores.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["item", "prompt", "threshold", "clip_intent",
                                          "kept_token_fraction", "status", "run_dir"])
        w.writeheader()
        for r in heldout_rows:
            w.writerow(r)
    return heldout_rows


def item14_collapse_check(out_dir, model, proc, device):
    """Single targeted extra run (not part of the 72-run grid or the 20-item
    held-out confirmation): item 14's own prompt at threshold=0.0, to answer
    the task's specific collapse-case question. Existing threshold=0.1 value
    (kept_token_fraction=0.001, clip_intent=0.4455) read from
    results/eval/metrics/20260901-105021/geom_corr_task15.json, NOT re-run."""
    log_dir = os.path.join(out_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    tag = "item14_collapse_T0.0"
    print(f"  item14 collapse-check T=0.0: running ...", flush=True)
    r = run_one(ITEM14_EN_PROMPT, 0.0, log_dir, tag)
    result = dict(prompt=ITEM14_EN_PROMPT, threshold=0.0, status=r["status"],
                 run_dir=r["run_dir"], kept_tokens=r["kept_tokens"], total_tokens=r["total_tokens"])
    if r["status"] == "ok":
        result["clip_intent"] = round(score_run(model, proc, r["run_dir"], ITEM14_EN_PROMPT, device), 6)
        if r["kept_tokens"] and r["total_tokens"]:
            result["kept_token_fraction"] = round(int(r["kept_tokens"]) / int(r["total_tokens"]), 6)
    print(f"    -> {result}")
    return result


def main():
    ts = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = os.path.join(OUT_ROOT, ts)
    os.makedirs(out_dir, exist_ok=True)

    meta_path = os.path.join(out_dir, "meta.json")
    meta = dict(
        task="Task 32 -- sparse-conditioning threshold sweep (C1)",
        precommitment=PRECOMMIT,
        written_before_any_run=_dt.datetime.now().isoformat(timespec="seconds"),
        commit_at_precommit_time=_commit(),
        threshold_grid=GRID,
        dev_set=dict(
            source="scripts/eval/patch11_fa_en_sweep.py: GROUP_B (the natural "
                   "correct-English equivalents of the 12 Week-3 Persian dev prompts "
                   "in refiner_prompts_fa.txt / GROUP_A)",
            prompts=DEV_PROMPTS_EN,
        ),
        selection_rule=SELECTION_RULE,
        tiebreak_rule=TIEBREAK_RULE,
        seed=SEED,
        condition="3 = --use-refiner --use-sparse-cond (backbone triposr, no verify-loop)",
        noise_floor_reference="0.0556 (Task 28 Part A, mean within-item seed sd at condition 3)",
        bootstrap=dict(n=BOOT_N, seed=BOOT_SEED),
    )
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[PRE-COMMIT WRITTEN] {meta_path}")
    print(f"[threshold_sweep] out_dir={out_dir}")
    print(f"[threshold_sweep] grid={GRID}")
    print(f"[threshold_sweep] dev prompts (from patch11_fa_en_sweep.GROUP_B): {DEV_PROMPTS_EN}")

    print("\n=== STAGE 1: dev sweep (6 thresholds x 12 items = 72 runs) ===")
    dev_rows, means, selected, model, proc, device = stage1_dev_sweep(out_dir, meta)

    spread = max(m for m in means.values() if m is not None) - min(m for m in means.values() if m is not None)
    exceeds_floor = spread > NOISE_FLOOR

    print("\n=== DEV MEANS ===")
    for t in GRID:
        marker = "  <-- SELECTED" if t == selected else ""
        print(f"  T={t:<5} mean clip_intent = {means[t]}{marker}")
    print(f"\ndev-sweep spread (max-min mean clip_intent) = {round(spread, 6)}  "
          f"vs noise floor {NOISE_FLOOR}  -> spread {'EXCEEDS' if exceeds_floor else 'DOES NOT EXCEED'} the noise floor")
    print(f"selected threshold (rule: {SELECTION_RULE}; tiebreak: {TIEBREAK_RULE}) = {selected}")

    heldout_rows = None
    heldout_stats = None
    if selected == 0.1:
        print("\n=== STAGE 2: SKIPPED -- selected threshold IS 0.1; existing held-out "
              "condition-3 results (results/eval/metrics/20260901-105021/scores_corrected.csv) "
              "are reused as-is. ===")
    else:
        print(f"\n=== STAGE 2: held-out confirmation at T={selected} (20 EN items) ===")
        heldout_rows = stage2_heldout(selected, out_dir, model, proc, device)

        idx = {p: i + 1 for i, p in enumerate(S.EN_PROMPTS)}
        existing = {}
        for r in csv.DictReader(open(MAIN_SCORES)):
            if r["group"] == "EN" and r["condition"] == "3":
                existing[idx[r["prompt"]]] = float(r["clip_intent"])

        pairs = [(it, r["clip_intent"], existing[it]) for it, r in
                ((row["item"], row) for row in heldout_rows)
                if r["status"] == "ok" and r["clip_intent"] != "" and it in existing]
        new_vals = [p[1] for p in pairs]
        old_vals = [p[2] for p in pairs]
        deltas = [n - o for n, o in zip(new_vals, old_vals)]
        wil = wilcoxon_signed_rank(new_vals, old_vals)
        sgn = sign_test(new_vals, old_vals)
        ci = boot_ci_mean_diff(new_vals, old_vals, n=BOOT_N, seed=BOOT_SEED)
        d = cohens_d_paired(new_vals, old_vals)
        heldout_stats = dict(
            n=len(pairs), mean_delta=round(float(np.mean(deltas)), 6),
            sd_delta=round(float(np.std(deltas, ddof=1)), 6) if len(deltas) > 1 else None,
            cohens_d=round(d, 4) if d == d else None,
            wilcoxon_p_exact=wil["p_exact"], wilcoxon_n=wil["n"],
            sign_test_p_exact=sgn["p_exact"], sign_test_pos_neg=f"{sgn['n_pos']}/{sgn['n_neg']}",
            boot_ci95=[round(ci[0], 6), round(ci[1], 6)],
            n_improved=sum(1 for x in deltas if x > 0), n_worsened=sum(1 for x in deltas if x < 0),
            n_tied=sum(1 for x in deltas if x == 0),
        )
        print(f"\n=== HELD-OUT: T={selected} vs existing T=0.1 (paired, n={heldout_stats['n']}) ===")
        print(f"  mean_delta={heldout_stats['mean_delta']}  sd={heldout_stats['sd_delta']}  "
              f"cohens_d={heldout_stats['cohens_d']}")
        print(f"  improved/worsened/tied = {heldout_stats['n_improved']}/"
              f"{heldout_stats['n_worsened']}/{heldout_stats['n_tied']}")
        print(f"  wilcoxon p_exact={heldout_stats['wilcoxon_p_exact']}  "
              f"sign_test p_exact={heldout_stats['sign_test_p_exact']}")
        print(f"  bootstrap 95% CI = {heldout_stats['boot_ci95']}")

    print("\n=== ITEM-14 COLLAPSE CHECK (T=0.0 vs existing T=0.1) ===")
    item14 = item14_collapse_check(out_dir, model, proc, device)
    print(f"  T=0.1 (existing, geom_corr_task15.json): kept_token_fraction="
          f"{ITEM14_T01_KEPT_FRACTION}  clip_intent=0.4455")
    print(f"  T=0.0 (this run): {item14}")

    result = dict(
        dev_means=means, selected_threshold=selected,
        dev_sweep_spread=round(spread, 6), noise_floor=NOISE_FLOOR,
        spread_exceeds_noise_floor=exceeds_floor,
        heldout_stage_ran=(selected != 0.1),
        heldout_stats=heldout_stats,
        item14_collapse_check=item14,
    )
    with open(os.path.join(out_dir, "result_summary.json"), "w") as f:
        json.dump(result, f, indent=2)

    # ---- report.md ----
    lines = []
    lines.append("# Task 32 -- sparse-conditioning threshold sweep\n")
    lines.append(f"**Pre-commitment (written before any run):** {PRECOMMIT}\n")
    lines.append(f"**Dev set:** GROUP_B, `scripts/eval/patch11_fa_en_sweep.py` "
                f"(EN equivalents of the 12 Week-3 Persian dev prompts):\n")
    for i, p in enumerate(DEV_PROMPTS_EN, 1):
        lines.append(f"  {i}. {p}")
    lines.append(f"\n**Grid:** {GRID}   **selection rule:** {SELECTION_RULE}   "
                f"**tiebreak:** {TIEBREAK_RULE}\n")
    lines.append("## Dev means\n")
    lines.append("| threshold | mean clip_intent |")
    lines.append("|---|---|")
    for t in GRID:
        marker = " **<- selected**" if t == selected else ""
        lines.append(f"| {t} | {means[t]}{marker} |")
    lines.append(f"\n**Dev-sweep spread (max-min):** {round(spread, 6)} vs **noise floor** "
                f"{NOISE_FLOOR} -> spread {'EXCEEDS' if exceeds_floor else 'DOES NOT EXCEED'} the noise floor.\n")
    lines.append(f"**Selected threshold: {selected}**\n")
    if selected == 0.1:
        lines.append("## Stage 2: SKIPPED\nSelected threshold IS 0.1 -- existing held-out "
                     "condition-3 results are reused unchanged. Finding 3 stands as written.\n")
    else:
        lines.append(f"## Stage 2: held-out confirmation at T={selected}, n={heldout_stats['n']}\n")
        lines.append(f"mean_delta={heldout_stats['mean_delta']}  sd={heldout_stats['sd_delta']}  "
                    f"cohens_d={heldout_stats['cohens_d']}\n")
        lines.append(f"improved/worsened/tied = {heldout_stats['n_improved']}/"
                    f"{heldout_stats['n_worsened']}/{heldout_stats['n_tied']}\n")
        lines.append(f"wilcoxon p_exact={heldout_stats['wilcoxon_p_exact']}  "
                    f"sign_test p_exact={heldout_stats['sign_test_p_exact']}  "
                    f"bootstrap 95% CI={heldout_stats['boot_ci95']}\n")
    lines.append("## Item-14 collapse check\n")
    lines.append(f"T=0.1 (existing): kept_token_fraction={ITEM14_T01_KEPT_FRACTION}, clip_intent=0.4455\n")
    lines.append(f"T=0.0 (this run): {item14}\n")
    with open(os.path.join(out_dir, "report.md"), "w") as f:
        f.write("\n".join(lines))

    print(f"\n[threshold_sweep] wrote {out_dir}/{{meta.json,runs.tsv,dev_scores.csv,"
          f"result_summary.json,report.md" + (",heldout_scores.csv,runs_heldout.tsv" if heldout_rows else "") + "}}")


if __name__ == "__main__":
    main()

"""Task 14 -- recompute EN self-consistency for conditions 2/3/4 against the
ACTUAL enriched Stage-2 prompt (`<run_dir>/prompt_refined.txt`) that was fed to
SD-Turbo, replacing Task 12's duplicate-of-intent value.

Condition 1 (no refiner -> no prompt_refined.txt) is left as selfconsistency =
intent, unchanged. FA rows are unchanged (already used stage-1 translation).
clip_intent / imagereward_intent are NEVER touched.

Reads results/eval/metrics/<ts>/scores.csv, writes scores_corrected.csv +
rescore_log.json in the same dir. Env: envs/eval_metrics. GPU.

    envs/eval_metrics/bin/python scripts/eval/rescore_en_selfconsistency.py
"""

import csv
import json
import os
import sys

import torch
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "eval"))
from compute_metrics import (BASELINE_DIR, CLIP_W, clip_scores, imagereward_mean,  # noqa: E402
                             load_clip, load_imagereward)

METRICS_DIR = os.environ.get(
    "METRICS_DIR",
    os.path.join(ROOT, "results", "eval", "metrics", "20260901-105021"))


def main():
    src = os.path.join(METRICS_DIR, "scores.csv")
    rows = list(csv.DictReader(open(src, encoding="utf-8")))
    cols = list(rows[0].keys())

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")
    clip_m, clip_p = load_clip(device)
    rm = load_imagereward(device)
    print("models loaded.\n")

    log = []
    n_fixed = 0
    for r in rows:
        if not (r["group"] == "EN" and int(r["condition"]) in (2, 3, 4)):
            continue
        rd = os.path.join(BASELINE_DIR, r["run_id"])
        ref_path = os.path.join(rd, "prompt_refined.txt")
        if not os.path.isfile(ref_path):
            log.append({"run_id": r["run_id"], "condition": r["condition"],
                        "status": "SKIP -- no prompt_refined.txt"})
            continue
        enriched = open(ref_path, encoding="utf-8").read().strip()
        rdir = os.path.join(rd, "renders")
        vpaths = sorted(os.path.join(rdir, f) for f in os.listdir(rdir)
                        if f.lower().endswith(".png"))
        views = [Image.open(p).convert("RGB") for p in vpaths]

        new_clip = clip_scores(clip_m, clip_p, views, [enriched], device)[0]
        new_ir = imagereward_mean(rm, enriched, vpaths)

        old_clip = float(r["clip_selfconsistency"])
        old_ir = float(r["imagereward_selfconsistency"])
        r["clip_selfconsistency"] = round(new_clip, 4)
        r["imagereward_selfconsistency"] = round(new_ir, 4)
        n_fixed += 1
        log.append({
            "run_id": r["run_id"], "condition": int(r["condition"]),
            "enriched_ref": enriched,
            "clip_selfconsistency": {"old": old_clip, "new": round(new_clip, 4)},
            "imagereward_selfconsistency": {"old": old_ir, "new": round(new_ir, 4)},
        })
        print(f"  {r['group']} #{r['run_id'][-30:]:30} c{r['condition']}  "
              f"clip_self {old_clip:.3f}->{new_clip:.3f}   "
              f"ir_self {old_ir:.3f}->{new_ir:.3f}")

    out = os.path.join(METRICS_DIR, "scores_corrected.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    json.dump({
        "note": "Task 14: EN cond 2/3/4 self-consistency recomputed vs the "
                "enriched Stage-2 prompt (prompt_refined.txt). EN cond 1 and all "
                "FA rows unchanged. clip_intent/imagereward_intent untouched. "
                "ImageReward truncates text to 35 tokens (its fixed max_length) "
                "-- applies to all enriched refs consistently.",
        "rows_recomputed": n_fixed,
        "detail": log,
    }, open(os.path.join(METRICS_DIR, "rescore_log.json"), "w"),
        ensure_ascii=False, indent=2)
    print(f"\nrecomputed {n_fixed} EN rows -> {out}  (+ rescore_log.json)")


if __name__ == "__main__":
    main()

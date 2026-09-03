"""Task 22 -- CLIP + ImageReward scoring of the Task-21 neutral mesh renders,
TripoSR vs Hunyuan3D-2mini, over the 20 EN held-out items.

Reuses scripts/eval/compute_metrics.py's model loaders and metric functions
(load_clip / load_imagereward / clip_scores / imagereward_mean, same
CLIP_PATH / IMAGEREWARD_DIR / CLIP_W = 2.5, same
CLIP = 2.5*max(0, cos(img_emb, txt_emb)) formula) so the numbers are
comparable in kind to Week 6. compute_metrics.py itself is NOT modified.

Two text references per item, scored independently and per view:
  ref_full   = final_ablation_sweep.EN_PROMPTS[item-1]  (verbatim)
  ref_object = "a <obj>" / "an <obj>", obj = pipeline/verifier/verify.py
               parse_object() over KNOWN_OBJECTS on ref_full.
parse_object() lives in verify.py, whose module imports a transformers class
absent from envs/eval_metrics, so ref_object is derived in a subprocess under
a compatible interpreter (--helper-python, default envs/mllm/bin/python) that
imports the real verify.parse_object -- it is never hand-written here. If it
returns None for any item the script STOPS.

Aggregation: mean over the 6 views (Week-6 convention). No montage scoring.
frame_coverage_mean is carried into summary.csv as a DIAGNOSTIC only -- never a
weight, filter, or correction.

    envs/eval_metrics/bin/python scripts/eval/score_neutral_renders.py
"""

import argparse
import csv
import datetime as _dt
import json
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "eval"))
import compute_metrics as CM            # noqa: E402  (reused, not modified)
import final_ablation_sweep as S        # noqa: E402

from PIL import Image                   # noqa: E402

RENDER_DIRS = {
    "triposr": os.path.join(ROOT, "results", "week7_hunyuan_sweep", "renders_triposr"),
    "hunyuan": os.path.join(ROOT, "results", "week7_hunyuan_sweep", "renders_hunyuan"),
}
DIAG_TSV = os.path.join(ROOT, "results", "week7_hunyuan_sweep", "diagnostics.tsv")
BACKBONES = ["triposr", "hunyuan"]
N_ITEMS = 20
N_VIEWS = 6

FROZEN = {
    "F1": ("Primary metric = CLIP. ImageReward is computed but is SECONDARY. "
           "This is fixed now; it is not to be re-chosen based on which looks better."),
    "F2": ("Two text references per item, scored independently:\n"
           "  ref_full   = S.EN_PROMPTS[item-1]  (verbatim, as in compute_metrics.py)\n"
           "  ref_object = object-name-only, derived by pipeline/verifier/verify.py's\n"
           "               parse_object() over KNOWN_OBJECTS, formatted as\n"
           '               "a <object>" / "an <object>".\n'
           "Rationale for ref_object: the neutral render has no colour or material,\n"
           "so ref_full penalises both backbones on attributes that cannot be\n"
           "visible. ref_object isolates shape."),
    "F3": ("Headline = all 20 items, no exclusions. A SECONDARY analysis "
           "additionally reports the 17-item subset excluding items {2, 13, 14}. "
           "That exclusion list is FIXED NOW, derived from the Task 21 "
           "geometric/visual degeneracy flags, before any score exists. Do not "
           "add to or remove from it for any reason."),
    "F4": ("frame_coverage is a diagnostic to be measured and reported, never a "
           "correction, weight, or filter."),
    "F5": ("Aggregation = mean over the 6 views, matching the Week-6 convention "
           "in compute_metrics.py. No montage scoring."),
}
SECONDARY_EXCLUDE = [2, 13, 14]        # F3, fixed before any score exists


def derive_ref_objects(helper_py):
    """Run verify.parse_object() under a compatible interpreter. Returns
    {item: {"ref_full":..., "object":..., "ref_object":...}}."""
    prog = (
        "import json, sys, os\n"
        f"sys.path.insert(0, {os.path.join(ROOT, 'pipeline', 'verifier')!r})\n"
        f"sys.path.insert(0, {os.path.join(ROOT, 'scripts', 'eval')!r})\n"
        "import final_ablation_sweep as S\n"
        "from verify import parse_object\n"
        "out = {}\n"
        "for i, p in enumerate(S.EN_PROMPTS, 1):\n"
        "    o = parse_object(p)\n"
        "    ro = None if o is None else ((('an ' if o[0] in 'aeiou' else 'a ') + o))\n"
        "    out[i] = {'ref_full': p, 'object': o, 'ref_object': ro}\n"
        "print(json.dumps(out))\n"
    )
    r = subprocess.run([helper_py, "-c", prog], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"[score] ref_object helper failed ({helper_py}):\n{r.stderr}")
    data = json.loads(r.stdout)
    refs = {int(k): v for k, v in data.items()}
    missing = [i for i in range(1, N_ITEMS + 1)
               if i not in refs or refs[i]["object"] is None]
    if missing:
        raise SystemExit(
            f"[score] parse_object() returned None / no entry for item(s) {missing}. "
            "STOP: not hand-writing a replacement string (Task 22 STEP 1).")
    return refs


def load_frame_coverage():
    cov = {}
    with open(DIAG_TSV, encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            cov[(int(row["item"]), row["backbone"])] = float(row["frame_coverage_mean"])
    return cov


def view_paths(backbone, item):
    d = os.path.join(RENDER_DIRS[backbone], f"item{item:02d}")
    ps = [os.path.join(d, f"view_{v:02d}.png") for v in range(N_VIEWS)]
    for p in ps:
        if not os.path.isfile(p):
            raise SystemExit(f"[score] missing render: {p}")
    return ps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--helper-python",
                    default=os.path.join(ROOT, "envs", "mllm", "bin", "python"),
                    help="interpreter that can import pipeline/verifier/verify.py")
    ap.add_argument("--out-root",
                    default=os.path.join(ROOT, "results", "eval", "neutral_scores"))
    args = ap.parse_args()

    import torch

    refs = derive_ref_objects(args.helper_python)
    cov = load_frame_coverage()

    print("STEP 1 -- ref_full / ref_object (parse_object over KNOWN_OBJECTS):")
    print(f"{'item':>4}  {'ref_full':<52}  {'object':<14}  ref_object")
    for i in range(1, N_ITEMS + 1):
        r = refs[i]
        print(f"{i:>4}  {r['ref_full']:<52}  {r['object']:<14}  {r['ref_object']}")
    print()

    commit = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"],
                            capture_output=True, text=True).stdout.strip()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")
    print(f"CLIP        : {CM.CLIP_PATH}")
    print(f"ImageReward : {CM.IMAGEREWARD_DIR}")
    clip_m, clip_p = CM.load_clip(device)
    rm = CM.load_imagereward(device)
    print("models loaded.\n")

    ts = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = os.path.join(args.out_root, ts)
    os.makedirs(out_dir, exist_ok=True)

    score_rows = []
    summary_rows = []
    for item in range(1, N_ITEMS + 1):
        ref_full = refs[item]["ref_full"]
        ref_object = refs[item]["ref_object"]
        for bk in BACKBONES:
            vps = view_paths(bk, item)
            imgs = [Image.open(p).convert("RGB") for p in vps]
            per = {"clip_full": [], "clip_object": [],
                   "imagereward_full": [], "imagereward_object": []}
            for vi, (vp, vimg) in enumerate(zip(vps, imgs)):
                cf, co = CM.clip_scores(clip_m, clip_p, [vimg],
                                        [ref_full, ref_object], device)
                irf = CM.imagereward_mean(rm, ref_full, [vp])
                iro = CM.imagereward_mean(rm, ref_object, [vp])
                per["clip_full"].append(cf)
                per["clip_object"].append(co)
                per["imagereward_full"].append(irf)
                per["imagereward_object"].append(iro)
                score_rows.append({
                    "item": item, "backbone": bk, "view": vi,
                    "ref_full": ref_full, "ref_object": ref_object,
                    "clip_full": round(cf, 6), "clip_object": round(co, 6),
                    "imagereward_full": round(irf, 6),
                    "imagereward_object": round(iro, 6),
                })
            m = {k: sum(v) / len(v) for k, v in per.items()}
            summary_rows.append({
                "item": item, "backbone": bk,
                "ref_full": ref_full, "ref_object": ref_object,
                "clip_full": round(m["clip_full"], 6),
                "clip_object": round(m["clip_object"], 6),
                "imagereward_full": round(m["imagereward_full"], 6),
                "imagereward_object": round(m["imagereward_object"], 6),
                "frame_coverage_mean": cov.get((item, bk), ""),
            })
            print(f"item{item:02d} {bk:<7}  clip_full={m['clip_full']:.4f}  "
                  f"clip_object={m['clip_object']:.4f}  "
                  f"ir_full={m['imagereward_full']:.3f}  "
                  f"ir_object={m['imagereward_object']:.3f}")

    with open(os.path.join(out_dir, "scores.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "item", "backbone", "view", "ref_full", "ref_object",
            "clip_full", "clip_object", "imagereward_full", "imagereward_object"])
        w.writeheader()
        w.writerows(score_rows)

    with open(os.path.join(out_dir, "summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "item", "backbone", "ref_full", "ref_object",
            "clip_full", "clip_object", "imagereward_full", "imagereward_object",
            "frame_coverage_mean"])
        w.writeheader()
        w.writerows(summary_rows)

    meta = {
        "task": "TASK 22 -- Neutral-render scoring: TripoSR vs Hunyuan3D-2mini",
        "generated": _dt.datetime.now().isoformat(timespec="seconds"),
        "commit": commit,
        "frozen_F1_F5": FROZEN,
        "secondary_exclude_items": SECONDARY_EXCLUDE,
        "clip_model_path": CM.CLIP_PATH,
        "imagereward_dir": CM.IMAGEREWARD_DIR,
        "clip_formula": "clip = 2.5 * max(0, cos(img_emb, txt_emb)); "
                        "clip-vit-base-patch32 (ViT-B/32); mean over 6 views",
        "imagereward_impl": "THUDM/ImageReward v1.0 (image-reward pkg); mean over 6 views",
        "reused_from": "scripts/eval/compute_metrics.py "
                       "(load_clip, load_imagereward, clip_scores, imagereward_mean)",
        "helper_python_for_parse_object": args.helper_python,
        "inputs": {
            "renders_triposr": RENDER_DIRS["triposr"],
            "renders_hunyuan": RENDER_DIRS["hunyuan"],
            "diagnostics_tsv": DIAG_TSV,
        },
        "n_items": N_ITEMS, "backbones": BACKBONES, "n_views": N_VIEWS,
        "refs": {str(i): refs[i] for i in range(1, N_ITEMS + 1)},
        "device": device,
    }
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"\nwrote:\n  {out_dir}/scores.csv  ({len(score_rows)} rows)\n"
          f"  {out_dir}/summary.csv  ({len(summary_rows)} rows)\n"
          f"  {out_dir}/meta.json")
    print(f"OUT_DIR={out_dir}")


if __name__ == "__main__":
    main()

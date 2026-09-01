"""Task 12 -- CLIP Score + ImageReward for every completed run of the held-out
final-ablation sweep (results/eval/final_ablation_sweep/20260831-095548/).

READ-ONLY over existing artifacts. No pipeline, no regeneration. Env:
envs/eval_metrics (isolated). Models loaded from local paths (manual download --
see MODELS.md); NO network.

Implementations:
  * CLIP Score : transformers CLIPModel, openai/clip-vit-base-patch32 (ViT-B/32).
                 clip = 2.5 * max(0, cos(img_emb, txt_emb))   (Hessel et al. CLIPScore, w=2.5)
  * ImageReward: THUDM/ImageReward v1.0 (BLIP-based), via the `image-reward` pkg.

Both metrics are computed against the FINAL render set the verify() decision
saw -- `<run_dir>/renders/view_*.png` (for cond-4 the orchestrator already
copied the chosen iteration's renders there; for cond 1-3 it's the only set).
The per-run score is the MEAN over the 6 views.

Two reference texts per run, logged as separate columns:
  ref_intent          : the approved Task-10 English prompt for that item
                        (EN items use it directly; FA items use the English
                        equivalent of the same object+attributes).
  ref_selfconsistency : EN items -> identical to ref_intent (duplicated, not
                        recomputed). FA items -> the item's own stage-1 fa->en
                        translation (what the pipeline itself "thought").

Output: results/eval/metrics/<timestamp>/scores.csv  (+ meta.json).

    envs/eval_metrics/bin/python scripts/eval/compute_metrics.py
"""

import csv
import datetime as _dt
import json
import os
import sys

import torch
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "eval"))
import final_ablation_sweep as S  # noqa: E402

SWEEP_DIR = os.path.join(ROOT, "results", "eval", "final_ablation_sweep", "20260831-095548")
BASELINE_DIR = os.path.join(ROOT, "results", "baseline")
OUT_ROOT = os.path.join(ROOT, "results", "eval", "metrics")

CLIP_PATH = os.environ.get("CLIP_MODEL_DIR",
                           os.path.join(ROOT, "third_party", "clip-vit-base-patch32"))
IMAGEREWARD_DIR = os.environ.get("IMAGEREWARD_DIR",
                                 os.path.join(ROOT, "third_party", "ImageReward"))
CLIP_W = 2.5


def _die(msg):
    raise SystemExit(f"[metrics] {msg}")


def load_clip(device):
    from transformers import CLIPModel, CLIPProcessor
    if not os.path.isdir(CLIP_PATH):
        _die(f"CLIP model dir not found: {CLIP_PATH}\n"
             f"        Download openai/clip-vit-base-patch32 manually -- see MODELS.md.")
    m = CLIPModel.from_pretrained(CLIP_PATH).to(device).eval()
    p = CLIPProcessor.from_pretrained(CLIP_PATH)
    return m, p


def load_imagereward(device):
    # Build directly from the local .pt -- RM.load()'s ImageReward_download()
    # calls hf_hub_download unconditionally (no exists-check) and times out on
    # this sandbox. The bert-base-uncased *tokenizer* (~250KB) still fetches on
    # first use; small files succeed here.
    from ImageReward.ImageReward import ImageReward as _IR
    pt = os.path.join(IMAGEREWARD_DIR, "ImageReward.pt")
    cfg = os.path.join(IMAGEREWARD_DIR, "med_config.json")
    if not (os.path.isfile(pt) and os.path.isfile(cfg)):
        _die(f"ImageReward files not found in {IMAGEREWARD_DIR}\n"
             f"        Need ImageReward.pt + med_config.json -- see MODELS.md.")
    m = _IR(device=device, med_config=cfg).to(device)
    sd = torch.load(pt, map_location="cpu")
    miss, unexp = m.load_state_dict(sd, strict=False)
    if miss or unexp:
        print(f"[metrics] ImageReward load_state_dict: missing={len(miss)} "
              f"unexpected={len(unexp)}")
    m.eval()
    return m


def clip_scores(model, proc, views, texts, device):
    """views: list[PIL] ; texts: list[str] -> per-text mean 2.5*max(0,cos) over views."""
    imgs = proc(images=views, return_tensors="pt").to(device)
    txt = proc(text=texts, return_tensors="pt", padding=True, truncation=True).to(device)
    with torch.no_grad():
        ie = model.get_image_features(**imgs)
        te = model.get_text_features(**txt)
        ie = ie / ie.norm(dim=-1, keepdim=True)
        te = te / te.norm(dim=-1, keepdim=True)
        cos = te @ ie.T            # (n_texts, n_views)
    return [CLIP_W * max(0.0, float(cos[i].mean())) for i in range(len(texts))]


def imagereward_mean(rm, text, view_paths):
    s = rm.score(text, list(view_paths))
    s = s if isinstance(s, list) else [s]
    return float(sum(s) / len(s))


def main():
    if not os.path.isfile(os.path.join(SWEEP_DIR, "runs.tsv")):
        _die(f"sweep runs.tsv not found under {SWEEP_DIR}")
    state = S.load_state(os.path.join(SWEEP_DIR, "runs.tsv"))
    summ = json.load(open(os.path.join(SWEEP_DIR, "summary.json"), encoding="utf-8"))
    # cond-4 verdict + Task-11 identity classification, keyed (lang,item)
    verdict = {(r["lang"], r["item"]): r["final"] for r in summ["rows"] if r["cond"] == 4}
    idcls = {(r["lang"], r["item"]): r["classification"]
             for r in summ.get("cond4_classification", {}).get("per_item", [])}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")
    print(f"CLIP        : {CLIP_PATH}")
    print(f"ImageReward : {IMAGEREWARD_DIR}")
    clip_m, clip_p = load_clip(device)
    print("CLIP loaded, VRAM alloc %.2f GB" % (torch.cuda.memory_allocated() / 1e9
                                               if device == "cuda" else 0))
    rm = load_imagereward(device)
    print("ImageReward loaded, VRAM alloc %.2f GB" % (torch.cuda.memory_allocated() / 1e9
                                                      if device == "cuda" else 0))

    ts = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = os.path.join(OUT_ROOT, ts)
    os.makedirs(out_dir, exist_ok=True)
    cols = ["run_id", "group", "condition", "prompt", "clip_intent",
            "clip_selfconsistency", "imagereward_intent",
            "imagereward_selfconsistency", "identity_classification",
            "final_verdict"]
    rows = []
    failed = []

    items = sorted((k for k, v in state.items()
                    if S._is_done(v["status"]) and S.run_dir_complete(v["run_dir"])),
                   key=lambda k: (k[0], k[1], k[2]))
    for n, (lang, item, cond) in enumerate(items, 1):
        run_id = state[(lang, item, cond)]["run_dir"]
        rd = os.path.join(BASELINE_DIR, run_id)
        group = lang.upper()                       # EN / FA
        raw_prompt = (S.EN_PROMPTS if lang == "en" else S.FA_PROMPTS)[item - 1]
        ref_intent = S.EN_PROMPTS[item - 1]        # approved English prompt (same object/attrs)
        if lang == "en":
            ref_self = ref_intent
        else:
            tp = os.path.join(rd, "iter0", "prompt_translation.txt")
            if not os.path.isfile(tp):
                tp = os.path.join(rd, "prompt_translation.txt")
            ref_self = open(tp, encoding="utf-8").read().strip() if os.path.isfile(tp) else ""

        rdir = os.path.join(rd, "renders")
        vpaths = sorted(os.path.join(rdir, f) for f in os.listdir(rdir)
                        if f.lower().endswith(".png")) if os.path.isdir(rdir) else []
        if len(vpaths) < 1:
            failed.append((run_id, f"{group} item{item} c{cond}", "no render pngs"))
            continue
        try:
            views = [Image.open(p).convert("RGB") for p in vpaths]
            if lang == "en":
                ci = clip_scores(clip_m, clip_p, views, [ref_intent], device)[0]
                cs = ci
                ii = imagereward_mean(rm, ref_intent, vpaths)
                isf = ii
            else:
                ci, cs = clip_scores(clip_m, clip_p, views, [ref_intent, ref_self], device)
                ii = imagereward_mean(rm, ref_intent, vpaths)
                isf = imagereward_mean(rm, ref_self, vpaths)
        except Exception as e:
            failed.append((run_id, f"{group} item{item} c{cond}", repr(e)))
            continue

        rows.append({
            "run_id": run_id, "group": group, "condition": cond, "prompt": raw_prompt,
            "clip_intent": round(ci, 4), "clip_selfconsistency": round(cs, 4),
            "imagereward_intent": round(ii, 4), "imagereward_selfconsistency": round(isf, 4),
            "identity_classification": idcls.get((lang, item), "n/a") if cond == 4 else "n/a",
            "final_verdict": verdict.get((lang, item), "n/a") if cond == 4 else "n/a",
        })
        print(f"[{n:3}/{len(items)}] {group} #{item:02d} c{cond}  "
              f"clip_i={ci:.3f} clip_s={cs:.3f} ir_i={ii:.3f} ir_s={isf:.3f}")

    with open(os.path.join(out_dir, "scores.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    json.dump({
        "generated": _dt.datetime.now().isoformat(timespec="seconds"),
        "sweep_dir": SWEEP_DIR,
        "clip_impl": "transformers CLIPModel openai/clip-vit-base-patch32 (ViT-B/32); "
                     "clip = 2.5*max(0,cos), mean over 6 views",
        "imagereward_impl": "THUDM/ImageReward v1.0 (image-reward pkg); mean over 6 views",
        "scored": len(rows), "failed": failed,
        "note": "en14c2 not scored -- N/A (TripoSR marching-cubes failure, no renders).",
    }, open(os.path.join(out_dir, "meta.json"), "w"), ensure_ascii=False, indent=2)

    print(f"\nscored {len(rows)} runs -> {out_dir}/scores.csv")
    if failed:
        print(f"FAILED to score {len(failed)}:")
        for rid, tag, why in failed:
            print(f"  {tag}  {rid}  -- {why}")
    else:
        print("no scoring failures.")


if __name__ == "__main__":
    main()

"""Week-4 Sparse Conditioning -- step-3 litmus: CONTINUOUS frac mask (no threshold).

Same input / alpha / pre-processing as week4_sparse_cond_litmus.py. The only
change vs step 2: the cross-attention keep-mask is the raw 32x32 per-patch
foreground fraction in [0,1] (after the 16x16 pooling), fed straight in with NO
threshold. CLS stays hard-kept at 1.0. Transformer1D's existing
(1 - mask) * -10000 already accepts any real value in [0,1], so this is purely
"delete the threshold line", not a change to how the mask is passed.

Decision criterion is PRE-REGISTERED (see the week-4 handoff) and is NOT to be
revisited after seeing numbers:
  * continuous closer-to / on par with T=0.1 on dvolume/dverts/watertight
    -> continuous becomes the final default
  * otherwise -> T=0.1 stays the final default
Either way: no further threshold/formula tuning after this. Real quality
judgement is deferred to the week 6-7 quantitative ablation.

Env : envs/triposr
Run : envs/triposr/bin/python experiments/week4_sparse_cond_litmus_continuous.py
"""

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import sys
import json
import hashlib

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "third_party", "TripoSR"))

from einops import rearrange  # noqa: E402
from tsr.system import TSR  # noqa: E402

# reuse the step-2 helpers verbatim (same file, same dir)
from week4_sparse_cond_litmus import (  # noqa: E402
    INPUT, OUTDIR, DEVICE, MC_RES, GRID, N_TOKENS,
    build_i23d_input, alpha_patch_fraction, keep_mask_from_fraction,
    _patched_forward, sha256_file, chamfer,
)

KNOWN_BASELINE_OBJ_SHA_PREFIX = "27bced1d"


def run(model, image_list, keep_mask, tag, dtype, extract_mesh=True):
    mask_arg = None
    n_eff = {}
    if keep_mask is not None:
        km = keep_mask.float()
        n_eff = {
            "mask_min": float(km.min()), "mask_max": float(km.max()),
            "mask_mean": float(km.mean()),
            "patches_frac_gt_0": int((km[1:] > 0).sum()),
            "patches_frac_ge_0.5": int((km[1:] >= 0.5).sum()),
            "patches_frac_ge_0.9": int((km[1:] >= 0.9).sum()),
            "patches_frac_ge_0.99": int((km[1:] >= 0.99).sum()),
        }
        mask_arg = keep_mask.to(device=DEVICE, dtype=dtype).unsqueeze(0)
    with torch.no_grad():
        scene_codes = model(image_list, DEVICE, encoder_attention_mask=mask_arg)
    sc = scene_codes.detach().float()
    rec = {
        "tag": tag, "dtype": str(dtype).replace("torch.", ""),
        "scene_codes_nan": bool(torch.isnan(sc).any()),
        "scene_codes_inf": bool(torch.isinf(sc).any()),
        "scene_codes_absmax": float(sc.abs().max()),
        **n_eff,
    }
    if extract_mesh:
        try:
            m = model.extract_mesh(scene_codes, True, resolution=MC_RES)[0]
            p = os.path.join(OUTDIR, f"{tag}.obj")
            m.export(p)
            rec.update(mesh_ok=True, obj_sha256=sha256_file(p),
                       n_vertices=int(len(m.vertices)), n_faces=int(len(m.faces)),
                       volume=float(m.volume), watertight=bool(m.is_watertight))
            rec["_mesh"] = m
        except Exception as e:  # noqa: BLE001
            rec.update(mesh_ok=False, mesh_error=f"{type(e).__name__}: {e}")
    rec["_sc"] = sc
    return rec


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    image_list = [build_i23d_input(INPUT)]
    frac = alpha_patch_fraction(INPUT)                       # (32,32) in [0,1]

    cont_mask = torch.cat([torch.ones(1), frac.reshape(-1).clamp(0, 1)])   # CLS=1.0
    t01_mask = keep_mask_from_fraction(frac, 0.1).float()    # step-2 best

    model = TSR.from_pretrained(
        "stabilityai/TripoSR", config_name="config.yaml", weight_name="model.ckpt"
    )
    model.renderer.set_chunk_size(8192)
    TSR.forward = _patched_forward
    model.to(DEVICE).eval()

    base = run(model, image_list, None, "s3_baseline", torch.float32)
    cont = run(model, image_list, cont_mask, "continuous_mesh", torch.float32)
    t01 = run(model, image_list, t01_mask, "s3_T0.1", torch.float32)

    model.half()
    cont_fp16 = run(model, image_list, cont_mask, "continuous_fp16", torch.float16, extract_mesh=False)
    model.float()

    bm, bsc = base["_mesh"], base["_sc"]

    def vs_base(r):
        o = {"scene_codes_absdiff_mean": float((r["_sc"] - bsc).abs().mean())}
        if r.get("mesh_ok"):
            m = r["_mesh"]
            o.update(
                dverts=int(len(m.vertices) - len(bm.vertices)),
                dfaces=int(len(m.faces) - len(bm.faces)),
                dvolume=float(m.volume - bm.volume),
                volume_ratio=float(m.volume / bm.volume),
                chamfer=chamfer(np.asarray(m.vertices), np.asarray(bm.vertices)),
            )
        return o

    report = {
        "baseline": {k: v for k, v in base.items() if not k.startswith("_")},
        "continuous": {**{k: v for k, v in cont.items() if not k.startswith("_")}, "vs_baseline": vs_base(cont)},
        "T0.1": {**{k: v for k, v in t01.items() if not k.startswith("_")}, "vs_baseline": vs_base(t01)},
        "continuous_fp16": {k: v for k, v in cont_fp16.items() if not k.startswith("_")},
    }
    print(json.dumps(report, indent=2))
    with open(os.path.join(OUTDIR, "summary_step3_continuous.json"), "w") as f:
        json.dump(report, f, indent=2)

    print("\n================ STEP-3 VERDICT ================")
    print(f"baseline: sha={base['obj_sha256'][:12]} "
          f"(matches CLAUDE.md week-2 {KNOWN_BASELINE_OBJ_SHA_PREFIX}...: "
          f"{base['obj_sha256'].startswith(KNOWN_BASELINE_OBJ_SHA_PREFIX)})  "
          f"v={base['n_vertices']} vol={base['volume']:.4e} wt={base['watertight']}")
    for name, r in (("continuous", cont), ("T=0.1", t01)):
        c = vs_base(r)
        print(f"{name:>11}: eff_kept(frac>=.99)={r.get('patches_frac_ge_0.99','-')} "
              f"wt={r.get('watertight')}  dverts={c['dverts']:+d}  "
              f"dfaces={c['dfaces']:+d}  dvol={c['dvolume']:+.4e}  "
              f"vol_ratio={c['volume_ratio']:.2f}x  chamfer={c['chamfer']:.4e}  "
              f"nan={r['scene_codes_nan']} inf={r['scene_codes_inf']}")
    print(f"continuous_fp16: nan={cont_fp16['scene_codes_nan']} "
          f"inf={cont_fp16['scene_codes_inf']} absmax={cont_fp16['scene_codes_absmax']:.3e}")

    # pre-registered decision
    cc, tc = vs_base(cont), vs_base(t01)
    cont_ok = (
        cont.get("mesh_ok") and not cont["scene_codes_nan"] and not cont["scene_codes_inf"]
        and cont.get("watertight") is True
        and abs(cc["dvolume"]) <= abs(tc["dvolume"]) * 1.15
        and abs(cc["dverts"]) <= abs(tc["dverts"]) * 1.15
    )
    print("\nPRE-REGISTERED CRITERION: continuous is closer-to / on par with T=0.1 "
          "on dvolume + dverts + watertight?")
    print(f"  -> {cont_ok}   =>  FINAL DEFAULT = {'continuous (raw frac)' if cont_ok else 'T=0.1'}")


if __name__ == "__main__":
    main()

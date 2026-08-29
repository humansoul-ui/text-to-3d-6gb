"""Week-4 Sparse Conditioning -- ISOLATED litmus test (Route A: attention-bias mask).

This script is DELIBERATELY OUTSIDE the orchestrator. It is NOT imported by
scripts/run_baseline.py, adds NO --flag, and does NOT edit the vendored
third_party/TripoSR source.

Route A (decided in the week-4 handoff): background patch tokens are removed
from cross-attention by an ADDITIVE large-negative bias on their key columns,
not by physical deletion and not by zeroing K/V vectors. TripoSR's
Transformer1D already turns a 2-D {1=keep,0=drop} mask into a (1-mask)*-10000
bias and threads it into every one of the 16 decoder layers' cross-attention
(`attn2`). The ONLY thing missing upstream is that TSR.forward never forwards
an `encoder_attention_mask` into self.backbone(...). Here that is supplied via
a light monkeypatch on TSR.forward.

>>> NEXT STEP (not done here): when this graduates into the orchestrator behind
>>> `--use-sparse-cond`, the ~2-line TSR.forward change must be captured as
>>> patches/triposr_sparse_cond.patch, same pattern/re-apply procedure as the
>>> existing patches/triposr_skimage_marching_cubes.patch -- NOT a permanent
>>> monkeypatch living in pipeline code.

Env : envs/triposr
VRAM: ~3.7 GB (TripoSR i23d stage; Route A is VRAM-neutral -- K/V are still
      projected for all 1025 tokens, the background ones just get ~0 softmax
      weight).
Run : envs/triposr/bin/python experiments/week4_sparse_cond_litmus.py
"""

import os

# TripoSR does HEAD revalidation against huggingface.co on from_pretrained even
# for a fully-cached model; the WSL2 sandbox times those out (see CLAUDE.md
# "Network sandbox note"). Force offline -- the local HF cache is complete.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import sys
import json
import time
import hashlib

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "third_party", "TripoSR"))

from einops import rearrange  # noqa: E402  (after sys.path insert)
from tsr.system import TSR  # noqa: E402

INPUT = os.path.join(
    PROJECT_ROOT,
    "results/baseline/20260828-233818-triposr-a-red-ceramic-vase/image_masked.png",
)
OUTDIR = os.path.join(PROJECT_ROOT, "results/experiments/week4_sparse_cond_litmus")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MC_RES = 256               # matches pipeline/i23d/generate.py run_triposr
FG_RATIO = 0.85            # matches pipeline/i23d/generate.py run_triposr
GRID = 32                  # 512 / 16  (DINO ViT-B/16 patch grid = 32x32 = 1024)
N_TOKENS = GRID * GRID + 1  # 1025 (+1 CLS at index 0)
DEFAULT_THRESHOLD = 0.5     # a patch counts as foreground if >50% of its area is object
SENSITIVITY_THRESHOLDS = [0.1, 0.5, 0.9]

KNOWN_BASELINE_OBJ_SHA_PREFIX = "27bced1d"  # CLAUDE.md week-2 record for this input


# --------------------------------------------------------------------------- #
# resize_foreground -- vendored verbatim from pipeline/i23d/generate.py so the
# alpha channel goes through EXACTLY the geometry the RGB image sees before
# DINO. (generate.py itself vendored it from third_party/TripoSR/tsr/utils.py.)
# --------------------------------------------------------------------------- #
def _resize_foreground(image: Image.Image, ratio: float) -> Image.Image:
    arr = np.array(image)
    assert arr.shape[-1] == 4, "expected RGBA input"
    alpha = np.where(arr[..., 3] > 0)
    y1, y2, x1, x2 = alpha[0].min(), alpha[0].max(), alpha[1].min(), alpha[1].max()
    fg = arr[y1:y2, x1:x2]
    size = max(fg.shape[0], fg.shape[1])
    ph0, pw0 = (size - fg.shape[0]) // 2, (size - fg.shape[1]) // 2
    ph1, pw1 = size - fg.shape[0] - ph0, size - fg.shape[1] - pw0
    fg = np.pad(fg, ((ph0, ph1), (pw0, pw1), (0, 0)), mode="constant", constant_values=0)
    new_size = int(fg.shape[0] / ratio)
    p0 = (new_size - size) // 2
    p1 = new_size - size - p0
    fg = np.pad(fg, ((p0, p1), (p0, p1), (0, 0)), mode="constant", constant_values=0)
    return Image.fromarray(fg)


def build_i23d_input(masked_rgba_path: str) -> Image.Image:
    """Reproduce pipeline/i23d/generate.py run_triposr's pre-processing exactly:
    resize_foreground -> alpha-composite onto 0.5 grey -> RGB PIL."""
    rgba = Image.open(masked_rgba_path).convert("RGBA")
    rgba = _resize_foreground(rgba, FG_RATIO)
    a = np.array(rgba).astype(np.float32) / 255.0
    rgb = a[:, :, :3] * a[:, :, 3:4] + (1 - a[:, :, 3:4]) * 0.5
    return Image.fromarray((rgb * 255.0).astype(np.uint8))


def alpha_patch_fraction(masked_rgba_path: str) -> torch.Tensor:
    """32x32 grid of per-patch foreground area fraction in [0,1].

    Same two geometric transforms the RGB path applies: resize_foreground, then
    F.interpolate(512, bilinear, align_corners=False, antialias=True) -- so the
    alpha grid is pixel-aligned with what DINO tokenizes. Then a 16x16 block
    mean gives each of the 1024 patch tokens its foreground fraction.
    """
    rgba = Image.open(masked_rgba_path).convert("RGBA")
    fg = _resize_foreground(rgba, FG_RATIO)
    alpha = np.array(fg)[..., 3].astype(np.float32) / 255.0          # (H, W)
    a = torch.from_numpy(alpha)[None, None]                          # (1,1,H,W)
    a512 = torch.nn.functional.interpolate(
        a, (512, 512), mode="bilinear", align_corners=False, antialias=True
    )[0, 0].clamp_(0.0, 1.0)                                         # antialias can over/undershoot
    frac = a512.reshape(GRID, 16, GRID, 16).mean(dim=(1, 3))        # (32,32)
    return frac


def keep_mask_from_fraction(frac: torch.Tensor, threshold: float) -> torch.Tensor:
    """(1025,) bool. index 0 = CLS (always kept). > threshold => foreground."""
    patch_keep = (frac.reshape(-1) > threshold)
    return torch.cat([torch.ones(1, dtype=torch.bool), patch_keep])


def keep_mask_all_foreground() -> torch.Tensor:
    return torch.ones(N_TOKENS, dtype=torch.bool)


def keep_mask_extreme_center(block: int = 2) -> torch.Tensor:
    """CLS + only a `block`x`block` patch square at the grid centre. Everything
    else marked background -- the opposite-extreme stress case."""
    m = torch.zeros(GRID, GRID, dtype=torch.bool)
    lo = GRID // 2 - block // 2
    m[lo:lo + block, lo:lo + block] = True
    return torch.cat([torch.ones(1, dtype=torch.bool), m.reshape(-1)])


# --------------------------------------------------------------------------- #
# Route A monkeypatch: TSR.forward + one kwarg, forwarded straight into the
# backbone. This is the faithful shape of the eventual 2-line vendor patch.
# (The single extra `rgb_cond = rgb_cond.to(param_dtype)` line is litmus-only
# scaffolding so the fp16 edge probe can run; it is a no-op in fp32 and is NOT
# part of the Route-A production diff.)
# --------------------------------------------------------------------------- #
def _patched_forward(self, image, device, encoder_attention_mask=None):
    rgb_cond = self.image_processor(image, self.cfg.cond_image_size)[:, None].to(device)
    rgb_cond = rgb_cond.to(dtype=next(self.parameters()).dtype)  # litmus-only (fp16 probe)
    batch_size = rgb_cond.shape[0]

    input_image_tokens: torch.Tensor = self.image_tokenizer(
        rearrange(rgb_cond, "B Nv H W C -> B Nv C H W", Nv=1),
    )
    input_image_tokens = rearrange(input_image_tokens, "B Nv C Nt -> B (Nv Nt) C", Nv=1)

    tokens: torch.Tensor = self.tokenizer(batch_size)

    tokens = self.backbone(
        tokens,
        encoder_hidden_states=input_image_tokens,
        encoder_attention_mask=encoder_attention_mask,  # <-- the whole Route-A change
    )

    scene_codes = self.post_processor(self.tokenizer.detokenize(tokens))
    return scene_codes


# --------------------------------------------------------------------------- #
def sha256_file(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def chamfer(a_verts: np.ndarray, b_verts: np.ndarray, cap: int = 60000) -> float:
    """Symmetric mean nearest-neighbour distance between two vertex clouds."""
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(0)
    if len(a_verts) > cap:
        a_verts = a_verts[rng.choice(len(a_verts), cap, replace=False)]
    if len(b_verts) > cap:
        b_verts = b_verts[rng.choice(len(b_verts), cap, replace=False)]
    da, _ = cKDTree(b_verts).query(a_verts, k=1)
    db, _ = cKDTree(a_verts).query(b_verts, k=1)
    return float(da.mean() + db.mean())


def run_case(model, image_list, keep_mask, tag, dtype, extract_mesh=True):
    mask_arg = None
    n_keep = N_TOKENS
    if keep_mask is not None:
        n_keep = int(keep_mask.sum())
        mask_arg = keep_mask.to(device=DEVICE, dtype=dtype).unsqueeze(0)  # (1, 1025)

    torch.cuda.synchronize() if DEVICE == "cuda" else None
    t0 = time.time()
    with torch.no_grad():
        scene_codes = model(image_list, DEVICE, encoder_attention_mask=mask_arg)
    dt = time.time() - t0

    sc = scene_codes.detach().float()
    rec = {
        "tag": tag,
        "dtype": str(dtype).replace("torch.", ""),
        "tokens_kept": n_keep,
        "tokens_dropped": N_TOKENS - n_keep,
        "seconds": round(dt, 2),
        "scene_codes_nan": bool(torch.isnan(sc).any()),
        "scene_codes_inf": bool(torch.isinf(sc).any()),
        "scene_codes_absmax": float(sc.abs().max()),
        "scene_codes_mean": float(sc.mean()),
        "scene_codes_std": float(sc.std()),
    }

    if extract_mesh:
        try:
            meshes = model.extract_mesh(scene_codes, True, resolution=MC_RES)
            m = meshes[0]
            path = os.path.join(OUTDIR, f"{tag}.obj")
            m.export(path)
            rec.update(
                mesh_ok=True,
                obj_sha256=sha256_file(path),
                n_vertices=int(len(m.vertices)),
                n_faces=int(len(m.faces)),
                volume=float(m.volume),
                watertight=bool(m.is_watertight),
                bbox_min=[float(x) for x in m.bounds[0]],
                bbox_max=[float(x) for x in m.bounds[1]],
            )
            rec["_mesh"] = m
        except Exception as e:  # noqa: BLE001 -- litmus wants the failure text, not a traceback
            rec.update(mesh_ok=False, mesh_error=f"{type(e).__name__}: {e}")
    rec["_scene_codes"] = sc
    return rec


def strip_internal(rec: dict) -> dict:
    return {k: v for k, v in rec.items() if not k.startswith("_")}


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    assert os.path.isfile(INPUT), f"missing litmus input: {INPUT}"

    print(f"[cfg] device={DEVICE}  mc_res={MC_RES}  input={os.path.relpath(INPUT, PROJECT_ROOT)}")
    print(f"[cfg] default fg threshold = {DEFAULT_THRESHOLD}  (patch is foreground if >{DEFAULT_THRESHOLD} of its area is object)")

    image = build_i23d_input(INPUT)
    image.save(os.path.join(OUTDIR, "i23d_input.png"))
    image_list = [image]

    frac = alpha_patch_fraction(INPUT)
    # dump the patch fraction as a 32x32 heatmap PNG for eyeballing
    Image.fromarray((frac.numpy() * 255).astype(np.uint8)).resize((256, 256), Image.NEAREST).save(
        os.path.join(OUTDIR, "patch_fg_fraction.png")
    )
    print(f"[mask] patch fg-fraction: min={frac.min():.3f} max={frac.max():.3f} "
          f"mean={frac.mean():.3f}  (nonzero patches={int((frac > 0).sum())}/1024)")
    for t in sorted(set(SENSITIVITY_THRESHOLDS + [DEFAULT_THRESHOLD])):
        km = keep_mask_from_fraction(frac, t)
        print(f"[mask]   threshold={t:>4}  -> kept {int(km.sum())}/1025 "
              f"({int(km[1:].sum())} patch + CLS), dropped {N_TOKENS - int(km.sum())}")

    model = TSR.from_pretrained(
        "stabilityai/TripoSR", config_name="config.yaml", weight_name="model.ckpt"
    )
    model.renderer.set_chunk_size(8192)
    TSR.forward = _patched_forward  # Route A
    model.to(DEVICE).eval()

    results = []

    # 1) baseline: mask=None -> backbone gets encoder_attention_mask=None -> stock path
    base = run_case(model, image_list, None, "baseline_mesh", torch.float32)
    results.append(base)
    match = base.get("obj_sha256", "").startswith(KNOWN_BASELINE_OBJ_SHA_PREFIX)
    print(f"\n[baseline] sha={base.get('obj_sha256','?')[:12]}  "
          f"matches CLAUDE.md week-2 record({KNOWN_BASELINE_OBJ_SHA_PREFIX}...): {match}")
    print(f"[baseline] v={base['n_vertices']} f={base['n_faces']} "
          f"vol={base['volume']:.6e} watertight={base['watertight']}")

    # 2) no-op sanity: all-foreground mask -> bias is all-zero -> must equal baseline
    noop = run_case(model, image_list, keep_mask_all_foreground(), "noop_allfg_mesh", torch.float32)
    results.append(noop)

    # 3) headline sparse run at the default threshold
    sparse = run_case(
        model, image_list, keep_mask_from_fraction(frac, DEFAULT_THRESHOLD),
        f"sparse_mesh_T{DEFAULT_THRESHOLD}", torch.float32,
    )
    results.append(sparse)

    # 4) threshold sensitivity
    sens = []
    for t in SENSITIVITY_THRESHOLDS:
        if t == DEFAULT_THRESHOLD:
            sens.append(sparse)
            continue
        r = run_case(model, image_list, keep_mask_from_fraction(frac, t),
                     f"sparse_mesh_T{t}", torch.float32)
        results.append(r)
        sens.append(r)

    # 5) extreme edge case (fp32): CLS + 2x2 centre patches only
    extreme = run_case(model, image_list, keep_mask_extreme_center(2), "extreme_center_mesh", torch.float32)
    results.append(extreme)

    # 6) cheap, SEPARATE fp16 edge probe (CLAUDE.md rule: do not generalise "fp16
    #    is broken" -- probe it directly). scene_codes NaN/Inf only; fp16 mesh
    #    extraction has its own unrelated dtype pitfalls so it is not the signal.
    model.half()
    fp16_noop = run_case(model, image_list, keep_mask_all_foreground(),
                         "fp16_noop", torch.float16, extract_mesh=False)
    fp16_extreme = run_case(model, image_list, keep_mask_extreme_center(2),
                            "fp16_extreme_center", torch.float16, extract_mesh=False)
    fp16_sparse = run_case(model, image_list, keep_mask_from_fraction(frac, DEFAULT_THRESHOLD),
                           "fp16_sparse_T%s" % DEFAULT_THRESHOLD, torch.float16, extract_mesh=False)
    results += [fp16_noop, fp16_extreme, fp16_sparse]
    model.float()

    # ------------------------------------------------------------------ report
    base_sc = base["_scene_codes"]
    base_m = base.get("_mesh")

    def cmp_to_baseline(rec):
        out = {}
        sc = rec["_scene_codes"]
        if sc.shape == base_sc.shape:
            out["scene_codes_absdiff_max"] = float((sc - base_sc).abs().max())
            out["scene_codes_absdiff_mean"] = float((sc - base_sc).abs().mean())
        if rec.get("mesh_ok") and base_m is not None and "_mesh" in rec:
            m = rec["_mesh"]
            out["dverts"] = int(len(m.vertices) - len(base_m.vertices))
            out["dfaces"] = int(len(m.faces) - len(base_m.faces))
            out["dvolume"] = float(m.volume - base_m.volume)
            out["chamfer_to_baseline"] = chamfer(
                np.asarray(m.vertices), np.asarray(base_m.vertices)
            )
        return out

    print("\n================ LITMUS REPORT ================")
    summary = []
    for rec in results:
        line = strip_internal(rec)
        if rec["tag"] != "baseline_mesh":
            line["vs_baseline"] = cmp_to_baseline(rec)
        summary.append(line)
        print(json.dumps(line, indent=2))

    with open(os.path.join(OUTDIR, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # ------------------------------------------------------ pass/fail verdicts
    print("\n================ VERDICTS ================")

    noop_cmp = cmp_to_baseline(noop)
    noop_is_noop = (
        noop.get("mesh_ok")
        and noop_cmp.get("scene_codes_absdiff_max", 1e9) < 1e-3
        and noop_cmp.get("dverts") == 0
        and noop_cmp.get("dfaces") == 0
        and abs(noop_cmp.get("dvolume", 1e9)) < 1e-6
    )
    print(f"[no-op == baseline] {noop_is_noop}  "
          f"(sha_equal={noop.get('obj_sha256') == base.get('obj_sha256')}, "
          f"scene_codes_absdiff_max={noop_cmp.get('scene_codes_absdiff_max'):.3e}, "
          f"dverts={noop_cmp.get('dverts')}, dfaces={noop_cmp.get('dfaces')}, "
          f"dvolume={noop_cmp.get('dvolume'):.3e})")

    sp_cmp = cmp_to_baseline(sparse)
    sparse_differs = (
        sparse.get("mesh_ok")
        and not sparse["scene_codes_nan"] and not sparse["scene_codes_inf"]
        and sp_cmp.get("chamfer_to_baseline", 0.0) > 1e-3
    )
    print(f"[sparse geometrically != baseline] {sparse_differs}  "
          f"(chamfer={sp_cmp.get('chamfer_to_baseline'):.4e}, "
          f"dverts={sp_cmp.get('dverts')}, dvolume={sp_cmp.get('dvolume'):.3e})")

    # threshold sensitivity
    print("[threshold sensitivity]")
    for r in sens:
        c = cmp_to_baseline(r)
        print(f"   T={r['tag'].split('_T')[-1]:>4}  kept={r['tokens_kept']:>4}  "
              f"nan={r['scene_codes_nan']} inf={r['scene_codes_inf']}  "
              f"chamfer_vs_base={c.get('chamfer_to_baseline'):.4e}  "
              f"dverts={c.get('dverts')}  vol={r.get('volume', float('nan')):.4e}")
    if len(sens) >= 2:
        ch = [cmp_to_baseline(r).get("chamfer_to_baseline", 0.0) for r in sens]
        spread = max(ch) - min(ch)
        print(f"   -> chamfer spread across thresholds = {spread:.4e}  "
              f"({'SENSITIVE' if spread > 5e-3 else 'not very sensitive'})")

    for r in (extreme, fp16_noop, fp16_extreme, fp16_sparse):
        crashed = (r.get("mesh_ok") is False)
        print(f"[edge {r['tag']:>22} | {r['dtype']:>7}] "
              f"nan={r['scene_codes_nan']} inf={r['scene_codes_inf']} "
              f"absmax={r['scene_codes_absmax']:.3e} "
              f"{'MESH_ERROR: ' + r.get('mesh_error','') if crashed else ('mesh_ok' if 'mesh_ok' in r else 'mesh_skipped')}")

    stable = not any(
        r["scene_codes_nan"] or r["scene_codes_inf"]
        for r in results
    )
    print(f"\n[OVERALL] no NaN/Inf in any case (fp32 + fp16, incl. extremes): {stable}")
    print(f"[artifacts] {os.path.relpath(OUTDIR, PROJECT_ROOT)}/  (*.obj, summary.json, patch_fg_fraction.png)")


if __name__ == "__main__":
    main()

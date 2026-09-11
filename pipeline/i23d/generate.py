"""Baseline pipeline stage (4) -- Image-to-3D.

Backbones:
  triposr   (default)  env: envs/triposr    -- single-forward LRM, ~3.8GB peak
  hunyuan3d (alt path)  env: envs/hunyuan3d  -- flow-matching DiT, ~5.6GB peak

Decision (see CLAUDE.md "Backbone Decision Rationale"): baseline defaults to
TripoSR. Hunyuan3D stays reachable via --backbone for the week-7 comparison
table; when it is used it MUST be seeded (torch.Generator manual_seed) per the
project's Evaluation Management rules.

Input : results/baseline/<run_id>/image_masked.png  (RGBA, background removed
        by stage (3) -- each backbone's OWN internal background remover is
        deliberately NOT used here; the rembg mask is on the critical path).
Outputs (into --output-dir):
  triposr  : mesh.obj  + scene_codes.pt   (scene_codes feed stage (5))
  hunyuan3d: mesh.glb                      (no NeRF renderer -> stage (5) skipped)
"""

import argparse
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _resize_foreground(image: Image.Image, ratio: float) -> Image.Image:
    """Crop the RGBA foreground to its bbox and pad to a centred square.

    Vendored verbatim from third_party/TripoSR/tsr/utils.py:resize_foreground so
    this stage does not import tsr.utils (which imports rembg at module load).
    The rembg call in TripoSR's own remove_background() is what we are replacing
    with stage (3); resize_foreground itself is unchanged.
    """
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


def _build_sparse_cond_mask(alpha_hw, cond_size=512, patch=16, threshold=0.1, device="cuda"):
    """Sparse Conditioning (Patch #2). rembg alpha -> cross-attention keep-mask.

    `alpha_hw`: foreground alpha as a float [0,1] array (H, W), taken AFTER
    _resize_foreground so its geometry matches the RGB image DINO tokenizes.
    Returns a (1, 1 + g*g) float tensor for TSR.forward(encoder_attention_mask=).
    g = cond_size // patch = 32 for TripoSR (DINO ViT-B/16, 512px). A patch is
    kept (1.0) if > `threshold` of its area is foreground; CLS (index 0) is
    always kept. `threshold=0.1` and this exact construction are the week-4
    litmus outcome -- see experiments/week4_sparse_cond_litmus*.py and the
    "Sparse Conditioning (Patch #2)" section of CLAUDE.md. Do not tune here.
    """
    g = cond_size // patch
    al = torch.from_numpy(np.ascontiguousarray(alpha_hw, dtype=np.float32))[None, None]
    al = torch.nn.functional.interpolate(
        al, (cond_size, cond_size), mode="bilinear", align_corners=False, antialias=True
    )[0, 0].clamp_(0.0, 1.0)
    frac = al.reshape(g, patch, g, patch).mean(dim=(1, 3))  # (g, g) per-patch fg fraction
    patch_keep = (frac.reshape(-1) > threshold).float()
    keep = torch.cat([torch.ones(1), patch_keep])  # CLS always kept
    return keep.to(device=device, dtype=torch.float32).unsqueeze(0)  # (1, 1 + g*g)


def _verify_mesh(path: str):
    import trimesh

    m = trimesh.load(path, force="mesh", process=False)
    vol = float(m.volume)  # signed volume; > 0 == outward-oriented, watertight
    print(
        f"[MESH] path={path} vertices={len(m.vertices)} faces={len(m.faces)} "
        f"volume={vol:.6e} watertight={m.is_watertight}"
    )
    if not np.isfinite(vol) or abs(vol) < 1e-12:
        raise SystemExit("ERROR: degenerate mesh (near-zero / non-finite volume).")


def run_triposr(args):
    sys.path.insert(0, os.path.join(PROJECT_ROOT, "third_party", "TripoSR"))
    from tsr.system import TSR

    torch.cuda.reset_peak_memory_stats()
    device = "cuda"

    model = TSR.from_pretrained(
        "stabilityai/TripoSR", config_name="config.yaml", weight_name="model.ckpt"
    )
    model.renderer.set_chunk_size(8192)
    model.to(device)

    # stage-(3) mask -> TripoSR's own foreground-fit + grey composite (the two
    # lines run.py applies after remove_background); remove_background skipped.
    rgba = Image.open(args.input).convert("RGBA")
    rgba = _resize_foreground(rgba, 0.85)
    a = np.array(rgba).astype(np.float32) / 255.0
    rgb = a[:, :, :3] * a[:, :, 3:4] + (1 - a[:, :, 3:4]) * 0.5
    image = Image.fromarray((rgb * 255.0).astype(np.uint8))
    image.save(os.path.join(args.output_dir, "i23d_input.png"))

    # Sparse Conditioning (Patch #2) -- opt-in. OFF: enc_mask stays None and the
    # forward call is byte-for-byte the week-2 baseline. ON: background patch
    # tokens get an additive -10000 bias in the decoder cross-attention (via the
    # triposr_sparse_cond.patch pass-through in TSR.forward).
    enc_mask = None
    if getattr(args, "use_sparse_cond", False):
        threshold = getattr(args, "sparse_cond_threshold", 0.1)
        enc_mask = _build_sparse_cond_mask(a[:, :, 3], threshold=threshold, device=device)
        kept, total = int(enc_mask.sum().item()), enc_mask.shape[1]
        print(f"[SPARSE-COND] on: threshold={threshold}  kept {kept}/{total} image tokens "
              f"(CLS + {kept - 1} fg patches), dropped {total - kept}")

    with torch.no_grad():
        scene_codes = model([image], device=device, encoder_attention_mask=enc_mask)

    torch.save(scene_codes.detach().cpu(), os.path.join(args.output_dir, "scene_codes.pt"))

    meshes = model.extract_mesh(scene_codes, True, resolution=256)
    mesh_path = os.path.join(args.output_dir, "mesh.obj")
    meshes[0].export(mesh_path)

    print(f"[VRAM] peak_reserved_mb={torch.cuda.max_memory_reserved() / 1024 ** 2:.1f}")
    print(f"[VRAM] peak_allocated_mb={torch.cuda.max_memory_allocated() / 1024 ** 2:.1f}")
    _verify_mesh(mesh_path)
    print(f"mesh_path: {mesh_path}")
    print(f"scene_codes: {os.path.join(args.output_dir, 'scene_codes.pt')}")


def run_hunyuan3d(args):
    sys.path.insert(0, os.path.join(PROJECT_ROOT, "third_party", "Hunyuan3D-2"))
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

    torch.cuda.reset_peak_memory_stats()

    # background already removed by stage (3); do NOT run BackgroundRemover.
    image = Image.open(args.input).convert("RGBA")

    pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        "tencent/Hunyuan3D-2mini", subfolder="hunyuan3d-dit-v2-mini"
    )
    generator = torch.Generator(device="cuda").manual_seed(args.seed)
    mesh = pipeline(image=image, generator=generator)[0]

    mesh_path = os.path.join(args.output_dir, "mesh.glb")
    mesh.export(mesh_path)

    print(f"[VRAM] peak_reserved_mb={torch.cuda.max_memory_reserved() / 1024 ** 2:.1f}")
    print(f"[VRAM] peak_allocated_mb={torch.cuda.max_memory_allocated() / 1024 ** 2:.1f}")
    _verify_mesh(mesh_path)
    print(f"mesh_path: {mesh_path}")
    print("[NOTE] hunyuan3d backbone has no NeRF renderer -- stage (5) multi-view "
          "render is skipped for this run (see CLAUDE.md Backbone Decision Rationale).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="image_masked.png (RGBA) from stage (3).")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--backbone", choices=["triposr", "hunyuan3d"], default="triposr")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--use-sparse-cond", action="store_true",
                    help="Sparse Conditioning (Patch #2, triposr only): mask rembg "
                         "background patch tokens out of the decoder cross-attention. "
                         "Default OFF = week-2 baseline, unchanged.")
    ap.add_argument("--sparse-cond-threshold", type=float, default=0.1,
                    help="Foreground-fraction keep threshold, passed straight through "
                         "to _build_sparse_cond_mask's existing `threshold` parameter "
                         "(that function is not modified). Default 0.1 matches the "
                         "frozen Week-4 value. Ignored unless --use-sparse-cond is set.")
    args = ap.parse_args()

    if args.use_sparse_cond and args.backbone != "triposr":
        raise SystemExit("--use-sparse-cond is only implemented for --backbone triposr.")

    os.makedirs(args.output_dir, exist_ok=True)
    t0 = time.time()
    if args.backbone == "triposr":
        run_triposr(args)
    else:
        run_hunyuan3d(args)
    print(f"[TIME] stage_seconds={time.time() - t0:.1f}")


if __name__ == "__main__":
    main()

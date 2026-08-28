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

    with torch.no_grad():
        scene_codes = model([image], device=device)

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
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    t0 = time.time()
    if args.backbone == "triposr":
        run_triposr(args)
    else:
        run_hunyuan3d(args)
    print(f"[TIME] stage_seconds={time.time() - t0:.1f}")


if __name__ == "__main__":
    main()

"""Baseline pipeline stage (5) -- Multi-view render (TripoSR backbone only).

Env: envs/triposr
VRAM: ~2-3GB (TSR decoder + NeRF renderer).

TripoSR ships no standalone render.py; the multi-view path lives inside
run.py behind --render, which calls TSR.render(scene_codes, n_views=30) to
produce a full turntable. get_spherical_cameras() spaces azimuths uniformly
via linspace(0, 360, n_views + 1)[:n_views], so requesting n_views=6 directly
yields 6 evenly spaced views (0/60/.../300 deg) -- no frame sub-sampling
needed. We call the same TSR.render() API run.py uses.

Input : scene_codes.pt written by stage (4) (TripoSR triplane codes).
Output: --output-dir/view_00.png .. view_0{N-1}.png  (RGB, 256x256).
"""

import argparse
import os
import sys
import time

import torch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene-codes", required=True, help="scene_codes.pt from stage (4).")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--n-views", type=int, default=6,
                    help="Uniform views around the object. Baseline uses 6 (must be 4-6).")
    args = ap.parse_args()

    if not 4 <= args.n_views <= 6:
        raise SystemExit(f"--n-views must be in [4, 6] for the baseline (got {args.n_views}).")

    os.makedirs(args.output_dir, exist_ok=True)
    sys.path.insert(0, os.path.join(PROJECT_ROOT, "third_party", "TripoSR"))
    from tsr.system import TSR

    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    device = "cuda"

    model = TSR.from_pretrained(
        "stabilityai/TripoSR", config_name="config.yaml", weight_name="model.ckpt"
    )
    model.renderer.set_chunk_size(8192)
    model.to(device)

    scene_codes = torch.load(args.scene_codes, map_location=device)
    if scene_codes.dim() == 1:
        scene_codes = scene_codes.unsqueeze(0)
    scene_codes = scene_codes.to(device)

    with torch.no_grad():
        views = model.render(scene_codes, n_views=args.n_views, return_type="pil")

    paths = []
    for i, img in enumerate(views[0]):
        p = os.path.join(args.output_dir, f"view_{i:02d}.png")
        img.save(p)
        paths.append(p)

    print(f"[VRAM] peak_reserved_mb={torch.cuda.max_memory_reserved() / 1024 ** 2:.1f}")
    print(f"[VRAM] peak_allocated_mb={torch.cuda.max_memory_allocated() / 1024 ** 2:.1f}")
    print(f"[TIME] stage_seconds={time.time() - t0:.1f}")
    print(f"[RENDER] n_views={args.n_views} saved={len(paths)}")
    print(f"renders_dir: {args.output_dir}")


if __name__ == "__main__":
    main()

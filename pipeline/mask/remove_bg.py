"""Baseline pipeline stage (3) -- Foreground mask / background removal with rembg.

Env: envs/mask  (rembg[cpu]==2.0.69, onnxruntime CPU-only, numpy<2)
VRAM: 0 -- this stage is CPU-only by design. A dedicated lightweight venv is
used (not envs/sdturbo / envs/triposr / envs/hunyuan3d) so onnxruntime can
never collide with the CUDA torch / numpy stacks of the GPU envs.

Input : RGB PNG from stage (2).
Output: RGBA PNG -- foreground pixels kept, background alpha = 0. This single
artifact is what stage (4) consumes (decision: the mask is on the critical
path, not just recorded), and is also the mask source for the week-4 Sparse
Conditioning patch.

Model file: u2net.onnx is expected at ~/.u2net/u2net.onnx (already present on
this machine). No network access is attempted.
"""

import argparse
import time

from PIL import Image
from rembg import new_session, remove

MODEL_NAME = "u2net"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Input RGB PNG.")
    ap.add_argument("--output", required=True, help="Output RGBA PNG.")
    args = ap.parse_args()

    t0 = time.time()
    session = new_session(MODEL_NAME)
    src = Image.open(args.input).convert("RGB")
    out = remove(src, session=session)  # returns RGBA
    if out.mode != "RGBA":
        out = out.convert("RGBA")
    out.save(args.output)

    alpha = out.split()[-1]
    lo, hi = alpha.getextrema()
    print(f"[VRAM] peak_reserved_mb=0.0 (cpu stage)")
    print(f"[TIME] stage_seconds={time.time() - t0:.1f}")
    print(f"[MASK] alpha_min={lo} alpha_max={hi} size={out.size[0]}x{out.size[1]}")
    if hi == 0:
        raise SystemExit("ERROR: mask is fully transparent -- rembg found no foreground.")
    print(f"saved: {args.output}")


if __name__ == "__main__":
    main()

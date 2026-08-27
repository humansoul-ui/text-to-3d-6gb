"""Step-6 smoke test: shape-only Hunyuan3D-2mini mesh generation from results/test_image.png.

Run from third_party/Hunyuan3D-2 (the model package needs to be importable from there):
    cd third_party/Hunyuan3D-2
    python ../../scripts/test_hunyuan3d_generate.py
"""

import os
import torch
from PIL import Image

from hy3dgen.rembg import BackgroundRemover
from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

MODEL_PATH = "tencent/Hunyuan3D-2mini"
SUBFOLDER = "hunyuan3d-dit-v2-mini"
IMAGE_PATH = "../../results/test_image.png"
OUTPUT_DIR = os.environ.get("HUNYUAN3D_OUTPUT_DIR", "../../results/hunyuan3d_output")
OUTPUT_PATH = f"{OUTPUT_DIR}/mesh.glb"
# Fixed seed for reproducible baseline/patched comparisons -- see CLAUDE.md
# "Evaluation management" section. Overridable for ad-hoc non-seeded runs.
SEED = int(os.environ.get("HUNYUAN3D_SEED", "42"))

os.makedirs(OUTPUT_DIR, exist_ok=True)

image = Image.open(IMAGE_PATH).convert("RGB")
rembg = BackgroundRemover()
image = rembg(image)

pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
    MODEL_PATH, subfolder=SUBFOLDER
)
generator = torch.Generator(device="cuda").manual_seed(SEED)
mesh = pipeline(image=image, generator=generator)[0]
mesh.export(OUTPUT_PATH)
print(f"saved: {OUTPUT_PATH} (seed={SEED})")

"""Step-4 smoke test: generate one image with SD-Turbo and save it to results/test_image.png.

PROMPT / OUTPUT_PATH can be overridden via env vars SD_TURBO_PROMPT /
SD_TURBO_OUTPUT_PATH (used by the week-1 re-verification script to test with a
second, different prompt without touching the original reference image).
"""

import os
import torch
from diffusers import AutoPipelineForText2Image

PROMPT = os.environ.get(
    "SD_TURBO_PROMPT",
    "a simple ceramic vase, plain white background, product photo, studio lighting",
)
OUTPUT_PATH = os.environ.get("SD_TURBO_OUTPUT_PATH", "results/test_image.png")

pipe = AutoPipelineForText2Image.from_pretrained(
    "stabilityai/sd-turbo", torch_dtype=torch.float16, variant="fp16"
)
pipe.to("cuda")
pipe.vae = pipe.vae.to(dtype=torch.float32)

_original_decode = pipe.vae.decode
def _decode_fp32(latents, *args, **kwargs):
    latents = latents.to(torch.float32)
    return _original_decode(latents, *args, **kwargs)
pipe.vae.decode = _decode_fp32

pipe.unet = pipe.unet.to(dtype=torch.float32)

_original_unet_forward = pipe.unet.forward
def _unet_forward_fp32(sample, timestep, *args, encoder_hidden_states=None, **kwargs):
    sample = sample.to(torch.float32)
    if encoder_hidden_states is not None:
        encoder_hidden_states = encoder_hidden_states.to(torch.float32)
    out = _original_unet_forward(
        sample, timestep, *args, encoder_hidden_states=encoder_hidden_states, **kwargs
    )
    if hasattr(out, "sample"):
        out.sample = out.sample.to(torch.float16)
    elif isinstance(out, tuple):
        out = tuple(t.to(torch.float16) if torch.is_tensor(t) else t for t in out)
    return out
pipe.unet.forward = _unet_forward_fp32

image = pipe(
    prompt=PROMPT,
    num_inference_steps=1,
    guidance_scale=0.0,
).images[0]

image.save(OUTPUT_PATH)
print(f"saved: {OUTPUT_PATH}")

"""Baseline pipeline stage (2) -- Text-to-Image with SD-Turbo.

Env: envs/sdturbo  (diffusers==0.40.0, transformers==5.15.1)
VRAM: ~2.5-3.5GB peak on the GTX 1660Ti (fp32 UNet+VAE, single step).

Input : raw user prompt (NO refiner in the baseline).
Output: a single 512x512 RGB PNG.

fp32 note: the GTX 1660Ti (Turing, no fast fp16 path) produces black/NaN
images from the stock fp16 SD-Turbo pipeline. The fix stabilised in week 1
(see scripts/test_sdturbo_generate.py) is to load the fp16 checkpoint for the
text encoder but run the UNet and VAE in fp32, casting activations at the
boundaries. That exact patch is reproduced here so the baseline matches the
week-1 smoke test byte-for-byte in behaviour.
"""

import argparse
import time

import torch
from diffusers import AutoPipelineForText2Image


def build_pipe():
    pipe = AutoPipelineForText2Image.from_pretrained(
        "stabilityai/sd-turbo", torch_dtype=torch.float16, variant="fp16"
    )
    pipe.to("cuda")

    # ---- week-1 fp32 stabilisation patch (verbatim from the smoke test) ----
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
    # ----------------------------------------------------------------------
    return pipe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", required=True, help="Raw user prompt (no refiner).")
    ap.add_argument("--output", required=True, help="Output PNG path.")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()

    pipe = build_pipe()
    generator = torch.Generator(device="cuda").manual_seed(args.seed)

    image = pipe(
        prompt=args.prompt,
        num_inference_steps=1,
        guidance_scale=0.0,
        generator=generator,
    ).images[0]

    image.save(args.output)

    print(f"[VRAM] peak_reserved_mb={torch.cuda.max_memory_reserved() / 1024 ** 2:.1f}")
    print(f"[VRAM] peak_allocated_mb={torch.cuda.max_memory_allocated() / 1024 ** 2:.1f}")
    print(f"[TIME] stage_seconds={time.time() - t0:.1f}")
    print(f"saved: {args.output} (seed={args.seed}, {image.size[0]}x{image.size[1]})")


if __name__ == "__main__":
    main()

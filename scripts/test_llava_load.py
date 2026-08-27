"""Step-7 smoke test: load llava-hf/llava-onevision-qwen2-0.5b-ov-hf and confirm it loads (no generate)."""

import torch
from transformers import AutoProcessor, LlavaOnevisionForConditionalGeneration

MODEL_ID = "/home/human/projects/thesis-3d-project/third_party/llava-onevision-qwen2-0.5b-ov-hf"

processor = AutoProcessor.from_pretrained(MODEL_ID)
model = LlavaOnevisionForConditionalGeneration.from_pretrained(
    MODEL_ID, dtype=torch.float16
).to("cuda")

print("بارگذاری موفق")

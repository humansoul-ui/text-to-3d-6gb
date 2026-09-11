"""Task 33B Step 0 -- load-test gate for Qwen2-VL-2B-Instruct BEFORE running
the full 40-call reproduction. Nothing else resident on the GPU. One montage,
one identity question, greedy, fp16. Reports peak allocated/reserved/
nvidia-smi and whether it fit. No fallback on OOM -- an honest OOM is the
reportable result.

    envs/mllm/bin/python experiments/qwen2vl_step0_loadtest.py
"""
import os
import subprocess
import sys
import time

import torch
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "pipeline", "verifier"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "eval"))
import verify as V                      # noqa: E402  (build_montage, parse_object, IDENTITY_Q)
import final_ablation_sweep as S        # noqa: E402

MODEL_DIR = os.path.join(ROOT, "third_party", "Qwen2-VL-2B-Instruct")
RENDER_DIR = os.path.join(ROOT, "results", "week7_hunyuan_sweep", "renders_triposr", "item01")


def nvidia_smi_used_mb():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True)
    return int(out.strip().splitlines()[0])


def main():
    print(f"[STEP0] model dir: {MODEL_DIR}")
    assert os.path.isdir(MODEL_DIR), "model dir missing"
    print(f"[STEP0] pre-load nvidia-smi used: {nvidia_smi_used_mb()} MiB (expect ~0, nothing else resident)")

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    processor = AutoProcessor.from_pretrained(MODEL_DIR)
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        MODEL_DIR, dtype=torch.float16).to("cuda")
    model.eval()
    t_load = time.time() - t0
    print(f"[STEP0] model loaded in {t_load:.1f}s")
    print(f"[STEP0] after-load allocated={torch.cuda.max_memory_allocated()/1024**2:.1f} MiB "
          f"reserved={torch.cuda.max_memory_reserved()/1024**2:.1f} MiB "
          f"nvidia-smi={nvidia_smi_used_mb()} MiB")

    obj = V.parse_object(S.EN_PROMPTS[0])
    assert obj is not None
    question = V.IDENTITY_Q.format(obj=obj)
    montage, files = V.build_montage(RENDER_DIR)
    print(f"[STEP0] question: {question!r}  montage from: {RENDER_DIR} ({files})")

    conversation = [{"role": "user", "content": [
        {"type": "image"}, {"type": "text", "text": question}]}]
    chat_text = processor.apply_chat_template(conversation, add_generation_prompt=True)
    inputs = processor(images=[montage], text=chat_text, return_tensors="pt").to(
        model.device, torch.float16)
    in_len = inputs["input_ids"].shape[1]
    print(f"[STEP0] prompt token length (incl. image tokens) = {in_len}")

    t1 = time.time()
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=8, do_sample=False, num_beams=1)
    dt = time.time() - t1
    answer = processor.decode(out[0][in_len:], skip_special_tokens=True).strip()

    peak_alloc = torch.cuda.max_memory_allocated() / 1024 ** 2
    peak_reserved = torch.cuda.max_memory_reserved() / 1024 ** 2
    smi_now = nvidia_smi_used_mb()
    print(f"[STEP0] raw answer: {answer!r}")
    print(f"[STEP0] generate() time: {dt:.2f}s")
    print(f"[STEP0] PEAK allocated = {peak_alloc:.1f} MiB")
    print(f"[STEP0] PEAK reserved  = {peak_reserved:.1f} MiB")
    print(f"[STEP0] nvidia-smi used (post-call)   = {smi_now} MiB")
    print(f"[STEP0] card total = 6144 MiB")
    print(f"[STEP0] FIT: {'YES' if smi_now < 6144 else 'NO -- OOM/overflow'}")


if __name__ == "__main__":
    main()

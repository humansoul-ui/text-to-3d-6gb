"""Week-3 litmus test for the Prompt Refiner backbone (Qwen/Qwen3-1.7B).

Run BEFORE trusting pipeline/prompt_refiner/refine.py. It is deliberately
standalone (does not import refine.py) and answers one question: does this model
produce a sane sentence on this GTX 1660Ti in the requested precision, or does it
come back NaN / garbage / stuck in an endless repetition loop (the failure mode
the fp16 SD-Turbo pipeline hit in week 1)?

    envs/refiner/bin/python scripts/test_refiner_litmus.py            # fp16 CUDA (default)
    envs/refiner/bin/python scripts/test_refiner_litmus.py --device cpu   # fp32 CPU escape hatch

Both modes are kept ready so the CPU-vs-GPU precision call can be made fast if
fp16 misbehaves -- that switch is an architectural decision and is NOT applied
here automatically.

Exit 0 = all checks passed. Exit 1 = something is wrong; read the printed report.
"""

import argparse
import os
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "pipeline", "prompt_refiner"))
from repetition_check import has_ngram_loop, max_consecutive_repeat  # noqa: E402

MODEL_ID = os.environ.get(
    "REFINER_MODEL_ID", os.path.join(PROJECT_ROOT, "third_party", "Qwen3-1.7B")
)

PROBES = [
    "a chair",
    "یک لیوان سرامیکی",          # "a ceramic mug" (Persian)
    "a small wooden desk lamp",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    args = ap.parse_args()

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("FAIL: --device cuda but torch.cuda.is_available() is False")
        return 1
    dtype = torch.float16 if device == "cuda" else torch.float32

    print(f"model   : {MODEL_ID}")
    print(f"device  : {device}   dtype: {dtype}")
    if not os.path.isdir(MODEL_ID):
        print(f"FAIL: model dir missing: {MODEL_ID}  (place weights per MODELS.md)")
        return 1

    t0 = time.time()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=dtype).to(device)
    model.eval()
    print(f"loaded in {time.time() - t0:.1f}s")

    sysmsg = ("Rewrite the user's request as ONE short English sentence describing a "
              "single object on a plain background. Output only that sentence.")

    all_ok = True
    for probe in PROBES:
        text = tok.apply_chat_template(
            [{"role": "system", "content": sysmsg},
             {"role": "user", "content": probe}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        enc = tok(text, return_tensors="pt").to(device)

        # (a) NaN/Inf check on the first-step logits
        with torch.no_grad():
            logits = model(**enc).logits
        finite = torch.isfinite(logits).all().item()

        # (b) greedy generation
        with torch.no_grad():
            out = model.generate(
                **enc, max_new_tokens=args.max_new_tokens, do_sample=False,
                num_beams=1, temperature=None, top_p=None, top_k=None,
                repetition_penalty=1.0,
                pad_token_id=tok.pad_token_id or tok.eos_token_id,
            )
        gen_ids = out[0][enc["input_ids"].shape[1]:].tolist()
        decoded = tok.decode(gen_ids, skip_special_tokens=True).strip()

        n_tok = len(gen_ids)
        uniq_ratio = len(set(gen_ids)) / max(n_tok, 1)
        max_rep = max_consecutive_repeat(gen_ids)
        ngram_loop = has_ngram_loop(gen_ids, n=3, k=4)
        has_latin = any("a" <= c.lower() <= "z" for c in decoded)

        checks = {
            "logits finite (no NaN/Inf)": finite,
            "non-empty output": len(decoded) > 0,
            "contains English letters": has_latin,
            "no token repeated >8x in a row": max_rep <= 8,
            "no back-to-back n-gram loop": not ngram_loop,
            "token diversity > 0.30": uniq_ratio > 0.30,
        }
        ok = all(checks.values())
        all_ok &= ok

        print("\n" + "=" * 72)
        print(f"probe   : {probe!r}")
        print(f"output  : {decoded!r}")
        print(f"stats   : gen_tokens={n_tok} uniq_ratio={uniq_ratio:.2f} "
              f"max_consec_repeat={max_rep} ngram_loop={ngram_loop}")
        for name, val in checks.items():
            print(f"   [{'PASS' if val else 'FAIL'}] {name}")
        print(f"verdict : {'PASS' if ok else 'FAIL'}")

    if device == "cuda":
        print("\n" + "-" * 72)
        print(f"VRAM peak reserved  : {torch.cuda.max_memory_reserved() / 1024**2:.1f} MiB")
        print(f"VRAM peak allocated : {torch.cuda.max_memory_allocated() / 1024**2:.1f} MiB")
        print(f"card capacity       : 6144 MiB")

    print("\n" + "#" * 72)
    print(f"LITMUS: {'ALL CHECKS PASSED' if all_ok else 'FAILURES PRESENT -- see report above'}")
    print("#" * 72)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())

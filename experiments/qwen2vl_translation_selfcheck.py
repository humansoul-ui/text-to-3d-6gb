"""Task 33B Step 3 -- Task 9 translation-fidelity self-check, reproduced with
Qwen2-VL-2B-Instruct's TEXT-ONLY path (confirmed working: a text-only chat
conversation, no image content, generates normally).

Same 12 Week-3 dev cases (experiments/translation_fidelity_litmus.py:DEV,
imported not modified), same system framing / user text
(pipeline/prompt_refiner/refine.py:_FIDELITY_SYSTEM / _fidelity_user_text,
imported not modified), same pre-committed adoption criterion, same parser
(refine.py:_parse_yes_no). Greedy decoding, seed 42 (belt-and-suspenders --
this call path has no sampling to seed).

    envs/mllm/bin/python experiments/qwen2vl_translation_selfcheck.py
"""
import csv
import datetime as _dt
import json
import os
import subprocess
import sys

import torch
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "pipeline", "prompt_refiner"))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from refine import _FIDELITY_SYSTEM, _fidelity_user_text, _parse_yes_no  # noqa: E402
from translation_fidelity_litmus import DEV, CRITERION                  # noqa: E402

MODEL_DIR = os.path.join(ROOT, "third_party", "Qwen2-VL-2B-Instruct")
OUT_ROOT = os.path.join(ROOT, "results", "eval", "task9_translation_selfcheck_qwen2vl")
SEED = 42


def _commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return None


def ask_text(model, processor, system, user, max_new_tokens=32):
    conversation = [
        {"role": "system", "content": [{"type": "text", "text": system}]},
        {"role": "user", "content": [{"type": "text", "text": user}]},
    ]
    chat_text = processor.apply_chat_template(conversation, add_generation_prompt=True)
    inputs = processor(text=chat_text, return_tensors="pt").to(model.device)
    in_len = inputs["input_ids"].shape[1]
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, num_beams=1)
    return processor.decode(out[0][in_len:], skip_special_tokens=True).strip()


def flag(reliable):
    return {True: "flagged_reliable", False: "flagged_unreliable", None: "unparseable"}[reliable]


def main():
    torch.manual_seed(SEED)
    print(f"[STEP3] loading {MODEL_DIR}")
    processor = AutoProcessor.from_pretrained(MODEL_DIR)
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        MODEL_DIR, dtype=torch.float16).to("cuda")
    model.eval()

    records = []
    for case_id, persian, translation, label in DEV:
        user = _fidelity_user_text(persian, translation)
        raw = ask_text(model, processor, _FIDELITY_SYSTEM, user)
        reliable = _parse_yes_no(raw)
        records.append(dict(case_id=case_id, persian=persian, stage1_translation=translation,
                            is_correct_reference=label, model_verdict=flag(reliable),
                            detected=(flag(reliable) == f"flagged_{label}"),
                            model_raw_answer=raw))
        print(f"  {case_id} [{label:10}] -> {flag(reliable):19} raw={raw!r}")

    n_rel = sum(1 for r in records if r["is_correct_reference"] == "reliable")
    n_unrel = sum(1 for r in records if r["is_correct_reference"] == "unreliable")
    rel_ok = sum(1 for r in records if r["is_correct_reference"] == "reliable"
                and r["model_verdict"] == "flagged_reliable")
    unrel_ok = sum(1 for r in records if r["is_correct_reference"] == "unreliable"
                  and r["model_verdict"] == "flagged_unreliable")
    adopt = (rel_ok == n_rel) and (unrel_ok >= 5)

    ts = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = os.path.join(OUT_ROOT, ts)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "per_case.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["case_id", "persian", "stage1_translation",
                                          "is_correct_reference", "model_verdict", "detected",
                                          "model_raw_answer"])
        w.writeheader()
        for r in records:
            w.writerow(r)

    meta = dict(
        task="Task 33B Step 3 -- Task 9 translation-fidelity self-check, Qwen2-VL-2B-Instruct text-only path",
        generated=_dt.datetime.now().isoformat(timespec="seconds"),
        seed=SEED, model_path=MODEL_DIR,
        decoding="greedy (do_sample=False, num_beams=1), max_new_tokens=32",
        criterion_verbatim=CRITERION,
        commit=_commit(),
        counts=dict(reliable_flagged_reliable=f"{rel_ok}/{n_rel}",
                   unreliable_flagged_unreliable=f"{unrel_ok}/{n_unrel}"),
        criterion_met=bool(adopt),
        decision="ADOPT" if adopt else "DO NOT ADOPT",
    )
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"\n=== STEP 3 RESULT ===")
    print(f"reliable flagged reliable: {rel_ok}/{n_rel}")
    print(f"unreliable flagged unreliable: {unrel_ok}/{n_unrel}")
    print(f"criterion: {CRITERION}")
    print(f"decision: {'ADOPT' if adopt else 'DO NOT ADOPT'}")
    print(f"\n[qwen2vl_translation_selfcheck] wrote {out_dir}/{{per_case.csv,meta.json}}")


if __name__ == "__main__":
    main()

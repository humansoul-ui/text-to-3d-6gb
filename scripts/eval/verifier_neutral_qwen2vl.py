"""TASK 33B Step 1/2 -- reproduces TASK 28 Part B EXACTLY, with Qwen2-VL-2B-
Instruct in place of LLaVA-OneVision-0.5B. Same 20 EN held-out items, same
neutral renders, same pipeline/verifier/verify.py build_montage()/
parse_object()/IDENTITY_Q/yn() (imported, not modified), same identity-only
binary question, colour/material/pattern excluded for the same reason
(neutral renders have no colour). Greedy decoding.

PRE-COMMITMENT (Task 33, restated verbatim): "Whatever the second model
returns will be reported as-is. If it does not show the acceptance bias,
finding 1 will be narrowed to LLaVA-OneVision-0.5B rather than claimed for
sub-2B verifiers in general. No model shopping: this is the first and only
alternative model tried, and its result stands."

Architectural decision (restated, Task 33B): plain fp16, no quantisation, no
smaller montage, no min/max_pixels capping -- Step 0's load test already
confirmed this fits (peak nvidia-smi 4733/6144 MiB on one call, nothing else
resident).

    envs/mllm/bin/python scripts/eval/verifier_neutral_qwen2vl.py
"""

import csv
import datetime as _dt
import json
import math
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "eval"))
sys.path.insert(0, os.path.join(ROOT, "pipeline", "verifier"))
import final_ablation_sweep as S           # noqa: E402
import verify as V                         # noqa: E402  (imported, not modified)

MODEL_DIR = os.path.join(ROOT, "third_party", "Qwen2-VL-2B-Instruct")
RENDERS = {
    "triposr": os.path.join(ROOT, "results", "week7_hunyuan_sweep", "renders_triposr"),
    "hunyuan": os.path.join(ROOT, "results", "week7_hunyuan_sweep", "renders_hunyuan"),
}
OUT_ROOT = os.path.join(ROOT, "results", "eval", "verifier_neutral_qwen2vl")
DEGENERATE_HUNYUAN = {2: "clock hands only", 13: "solid near-cubic block", 14: "hollow box shell"}
LLAVA_VERDICTS = os.path.join(ROOT, "results", "eval", "verifier_neutral", "20260906-210958", "verdicts.csv")

PRECOMMIT = (
    "Whatever the second model returns will be reported as-is. If it does not "
    "show the acceptance bias, finding 1 will be narrowed to "
    "LLaVA-OneVision-0.5B rather than claimed for sub-2B verifiers in general. "
    "No model shopping: this is the first and only alternative model tried, and "
    "its result stands."
)


def _commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return None


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return None
    m = min(b, c)
    tail = sum(math.comb(n, i) for i in range(m + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)


def ask_qwen2vl(model, processor, montage, question, max_new_tokens):
    import torch
    conversation = [{"role": "user", "content": [
        {"type": "image"}, {"type": "text", "text": question}]}]
    chat_text = processor.apply_chat_template(conversation, add_generation_prompt=True)
    inputs = processor(images=[montage], text=chat_text, return_tensors="pt").to(
        model.device, torch.float16)
    in_len = inputs["input_ids"].shape[1]
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, num_beams=1)
    return processor.decode(out[0][in_len:], skip_special_tokens=True).strip()


def main():
    import torch
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

    ts = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = os.path.join(OUT_ROOT, ts)
    mont_dir = os.path.join(out_dir, "montages")
    os.makedirs(mont_dir, exist_ok=True)

    if not os.path.isdir(MODEL_DIR):
        raise SystemExit(f"[verifier_neutral_qwen2vl] model dir missing: {MODEL_DIR}")

    # ---- GATE: parse_object on all 20 EN prompts (same as Task 28 Part B) ----
    parsed = {i: V.parse_object(S.EN_PROMPTS[i - 1]) for i in range(1, 21)}
    n_none = sum(1 for v in parsed.values() if v is None)
    print(f"[GATE] parse_object None count over 20 EN prompts: {n_none}")
    if n_none != 0:
        bad = [i for i, v in parsed.items() if v is None]
        raise SystemExit(f"[GATE] STOP -- parse_object returned None for items {bad}.")

    print(f"[verifier_neutral_qwen2vl] loading {MODEL_DIR}")
    torch.cuda.reset_peak_memory_stats()
    processor = AutoProcessor.from_pretrained(MODEL_DIR)
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        MODEL_DIR, dtype=torch.float16).to("cuda")
    model.eval()

    gen_settings = {"max_new_tokens": 8, "do_sample": False, "num_beams": 1,
                    "note": "identical settings to verify.ask() / Task 28 Part B, "
                            "model class swapped to Qwen2VLForConditionalGeneration"}

    rows = []
    for item in range(1, 21):
        obj = parsed[item]
        q = V.IDENTITY_Q.format(obj=obj)
        rec = {"item": item, "prompt": S.EN_PROMPTS[item - 1], "parsed_object": obj,
               "identity_question": q}
        for bk in ("triposr", "hunyuan"):
            rdir = os.path.join(RENDERS[bk], f"item{item:02d}")
            montage, files = V.build_montage(rdir)
            montage.save(os.path.join(mont_dir, f"{bk}_item{item:02d}.png"))
            raw = ask_qwen2vl(model, processor, montage, q, 8)
            verdict = V.yn(raw)
            rec[f"{bk}_raw"] = raw
            rec[f"{bk}_yn"] = {True: "yes", False: "no", None: "unparseable"}[verdict]
            rec[f"{bk}_accept"] = bool(verdict is True)
            rec[f"{bk}_views"] = ",".join(files)
        rows.append(rec)
        print(f"  item {item:2} {obj:14} tri={rec['triposr_yn']:11} ({rec['triposr_raw']!r})  "
              f"hun={rec['hunyuan_yn']:11} ({rec['hunyuan_raw']!r})")

    peak_alloc = torch.cuda.max_memory_allocated() / 1024 ** 2
    peak_reserved = torch.cuda.max_memory_reserved() / 1024 ** 2

    acc_tri = sum(r["triposr_accept"] for r in rows)
    acc_hun = sum(r["hunyuan_accept"] for r in rows)
    b = sum(1 for r in rows if r["triposr_accept"] and not r["hunyuan_accept"])
    c = sum(1 for r in rows if not r["triposr_accept"] and r["hunyuan_accept"])
    concord_acc = sum(1 for r in rows if r["triposr_accept"] and r["hunyuan_accept"])
    concord_rej = sum(1 for r in rows if not r["triposr_accept"] and not r["hunyuan_accept"])
    p_mcn = mcnemar_exact(b, c)

    degen = {i: {"note": DEGENERATE_HUNYUAN[i],
                 "hunyuan_yn": next(r["hunyuan_yn"] for r in rows if r["item"] == i),
                 "hunyuan_raw": next(r["hunyuan_raw"] for r in rows if r["item"] == i),
                 "hunyuan_accept": next(r["hunyuan_accept"] for r in rows if r["item"] == i)}
             for i in DEGENERATE_HUNYUAN}
    any_degen_accept = [i for i in degen if degen[i]["hunyuan_accept"]]
    item18 = next(r for r in rows if r["item"] == 18)

    # ---- model-vs-model agreement: Qwen2-VL vs LLaVA-OneVision, same renders ----
    model_agreement = None
    if os.path.isfile(LLAVA_VERDICTS):
        llava = {int(r["item"]): r for r in csv.DictReader(open(LLAVA_VERDICTS))}
        per_item_agree = []
        both_accept_models = 0
        both_reject_models = 0
        qwen_only_accept = 0
        llava_only_accept = 0
        for bk in ("triposr", "hunyuan"):
            for r in rows:
                it = r["item"]
                if it not in llava:
                    continue
                q_acc = r[f"{bk}_accept"]
                l_acc = llava[it][f"{bk}_accept"].strip().lower() in ("true", "1")
                agree = (q_acc == l_acc)
                per_item_agree.append(dict(item=it, backbone=bk, qwen2vl_accept=q_acc,
                                           llava_accept=l_acc, agree=agree))
                if q_acc and l_acc:
                    both_accept_models += 1
                elif (not q_acc) and (not l_acc):
                    both_reject_models += 1
                elif q_acc and not l_acc:
                    qwen_only_accept += 1
                else:
                    llava_only_accept += 1
        n_agree = sum(1 for x in per_item_agree if x["agree"])
        n_total = len(per_item_agree)
        p_mcn_models = mcnemar_exact(qwen_only_accept, llava_only_accept)
        model_agreement = dict(
            n_comparisons=n_total, n_agree=n_agree, agree_fraction=round(n_agree / n_total, 4),
            both_accept=both_accept_models, both_reject=both_reject_models,
            qwen_only_accept=qwen_only_accept, llava_only_accept=llava_only_accept,
            mcnemar_exact_two_sided_p_between_models=p_mcn_models,
            per_item=per_item_agree,
        )

    with open(os.path.join(out_dir, "verdicts.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "item", "prompt", "parsed_object", "identity_question",
            "triposr_yn", "triposr_accept", "triposr_raw",
            "hunyuan_yn", "hunyuan_accept", "hunyuan_raw",
            "triposr_views", "hunyuan_views"])
        w.writeheader()
        for r in rows:
            w.writerow(r)

    meta = {
        "task": "TASK 33B Step 1/2 -- Qwen2-VL-2B-Instruct reproduction of Task 28 Part B",
        "precommitment": PRECOMMIT,
        "generated": _dt.datetime.now().isoformat(timespec="seconds"),
        "commit": _commit(),
        "model_id": MODEL_DIR,
        "vram": dict(peak_allocated_mb=round(peak_alloc, 1), peak_reserved_mb=round(peak_reserved, 1)),
        "identity_question_template": V.IDENTITY_Q,
        "generation_settings": gen_settings,
        "excluded_by_design": "COLOUR / MATERIAL / PATTERN questions skipped -- neutral "
                              "renders have no colour; asking them would invalidate the comparison.",
        "renders": {k: os.path.relpath(v, ROOT) for k, v in RENDERS.items()},
        "gate_parse_object_none_count": n_none,
        "identity_accept_out_of_20": {"triposr": acc_tri, "hunyuan": acc_hun},
        "concordant": {"both_accept": concord_acc, "both_reject": concord_rej},
        "discordant": {"triposr_accept_hunyuan_reject_b": b,
                       "triposr_reject_hunyuan_accept_c": c,
                       "mcnemar_exact_two_sided_p": p_mcn},
        "degenerate_hunyuan_meshes": degen,
        "any_degenerate_hunyuan_accepted": any_degen_accept,
        "item18_triposr": {"note_task20": "Task 20 described the TripoSR item-18 render as "
                                          "an unrecognisable tangle",
                           "parsed_object": item18["parsed_object"],
                           "triposr_yn": item18["triposr_yn"],
                           "triposr_raw": item18["triposr_raw"],
                           "triposr_accept": item18["triposr_accept"]},
        "llava_oneVision_comparison_source": LLAVA_VERDICTS,
        "model_vs_model_agreement": model_agreement,
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("\n=== STEP 1/2 SUMMARY ===")
    print(f"VRAM this run: peak_allocated={peak_alloc:.1f} MiB peak_reserved={peak_reserved:.1f} MiB")
    if any_degen_accept:
        print(f"!!! Verifier ACCEPTED degenerate Hunyuan mesh(es): items {any_degen_accept}")
    else:
        print("Verifier accepted NONE of the 3 degenerate Hunyuan meshes (items 2, 13, 14).")
    print(f"identity accept /20: triposr={acc_tri}  hunyuan={acc_hun}")
    print(f"concordant: both_accept={concord_acc}  both_reject={concord_rej}")
    print(f"discordant: b(tri+/hun-)={b}  c(tri-/hun+)={c}  McNemar exact two-sided p={p_mcn}")
    for i in DEGENERATE_HUNYUAN:
        dd = degen[i]
        print(f"  degen item {i:2} ({dd['note']}): hunyuan -> {dd['hunyuan_yn']}  raw={dd['hunyuan_raw']!r}")
    print(f"  item 18 pipe wrench, TripoSR render: {item18['triposr_yn']}  raw={item18['triposr_raw']!r}")
    if model_agreement:
        print(f"\nMODEL-vs-MODEL agreement (Qwen2-VL vs LLaVA-OV, same 40 item/backbone renders):")
        print(f"  agree {model_agreement['n_agree']}/{model_agreement['n_comparisons']} "
              f"({model_agreement['agree_fraction']:.1%})")
        print(f"  both_accept={model_agreement['both_accept']}  both_reject={model_agreement['both_reject']}  "
              f"qwen_only_accept={model_agreement['qwen_only_accept']}  "
              f"llava_only_accept={model_agreement['llava_only_accept']}")
        print(f"  McNemar exact (between models) p={model_agreement['mcnemar_exact_two_sided_p_between_models']}")
    print(f"\n[verifier_neutral_qwen2vl] wrote {out_dir}/{{verdicts.csv,meta.json,montages/}}")


if __name__ == "__main__":
    main()

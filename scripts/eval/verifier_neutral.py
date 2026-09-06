"""TASK 28 Part B -- pipeline verifier (identity question only) on the existing
NEUTRAL-material renders of BOTH backbones. No 3D generation, no scoring.

For each of the 20 EN held-out items and each backbone (triposr, hunyuan):
  - 2x3 montage from the 6 neutral views via pipeline/verifier/verify.py's
    build_montage() (same tiling / same sorted view order)
  - object via that module's parse_object() over KNOWN_OBJECTS applied to
    S.EN_PROMPTS[item-1]
  - the pipeline's normal direct binary identity question
    verify.IDENTITY_Q = "Does the image show a {obj}? Answer yes or no."
    asked with verify.ask() -> LLaVA-OneVision-0.5B fp16,
    max_new_tokens=8, do_sample=False, num_beams=1  (pipeline settings)
  - verdict = verify.yn(raw answer): True -> identity accept.

COLOUR / MATERIAL / PATTERN questions are DELIBERATELY SKIPPED: neutral
renders have no colour, so those questions are meaningless here and asking
them would invalidate the TripoSR-vs-Hunyuan comparison.

verify.py is imported and reused, NOT modified.

    envs/mllm/bin/python scripts/eval/verifier_neutral.py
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

RENDERS = {
    "triposr": os.path.join(ROOT, "results", "week7_hunyuan_sweep", "renders_triposr"),
    "hunyuan": os.path.join(ROOT, "results", "week7_hunyuan_sweep", "renders_hunyuan"),
}
OUT_ROOT = os.path.join(ROOT, "results", "eval", "verifier_neutral")
DEGENERATE_HUNYUAN = {2: "clock hands only", 13: "solid near-cubic block", 14: "hollow box shell"}

PRECOMMIT = (
    "Whatever these experiments return will be reported as-is. No re-runs to "
    "chase a preferred outcome, no averaging over repeated attempts, no post-hoc "
    "exclusion of items. If the result weakens a thesis claim, the claim is "
    "weakened."
)


def _commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                       text=True).strip()
    except Exception:
        return None


def mcnemar_exact(b, c):
    """Two-sided exact McNemar (binomial p=0.5 on the b discordant vs c)."""
    n = b + c
    if n == 0:
        return None
    m = min(b, c)
    tail = sum(math.comb(n, i) for i in range(m + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)


def main():
    import torch
    from transformers import AutoProcessor, LlavaOnevisionForConditionalGeneration

    ts = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = os.path.join(OUT_ROOT, ts)
    mont_dir = os.path.join(out_dir, "montages")
    os.makedirs(mont_dir, exist_ok=True)

    if not os.path.isdir(V.MODEL_ID):
        raise SystemExit(f"[verifier_neutral] model dir missing: {V.MODEL_ID}")

    # ---- GATE: parse_object on all 20 EN prompts ----
    parsed = {i: V.parse_object(S.EN_PROMPTS[i - 1]) for i in range(1, 21)}
    n_none = sum(1 for v in parsed.values() if v is None)
    print(f"[GATE] parse_object None count over 20 EN prompts: {n_none}")
    if n_none != 0:
        bad = [i for i, v in parsed.items() if v is None]
        raise SystemExit(f"[GATE] STOP -- parse_object returned None for items {bad}; "
                         f"this path parses differently from the pipeline, comparison invalid.")

    print(f"[verifier_neutral] loading {V.MODEL_ID}")
    processor = AutoProcessor.from_pretrained(V.MODEL_ID)
    model = LlavaOnevisionForConditionalGeneration.from_pretrained(
        V.MODEL_ID, dtype=torch.float16).to("cuda")
    model.eval()

    gen_settings = {"max_new_tokens": 8, "do_sample": False, "num_beams": 1,
                    "note": "exactly verify.ask() -- pipeline identity-question settings"}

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
            raw = V.ask(model, processor, montage, q, 8)
            verdict = V.yn(raw)
            rec[f"{bk}_raw"] = raw
            rec[f"{bk}_yn"] = {True: "yes", False: "no", None: "unparseable"}[verdict]
            rec[f"{bk}_accept"] = bool(verdict is True)
            rec[f"{bk}_views"] = ",".join(files)
        rows.append(rec)
        print(f"  item {item:2} {obj:14} tri={rec['triposr_yn']:11} ({rec['triposr_raw']!r})  "
              f"hun={rec['hunyuan_yn']:11} ({rec['hunyuan_raw']!r})")

    acc_tri = sum(r["triposr_accept"] for r in rows)
    acc_hun = sum(r["hunyuan_accept"] for r in rows)
    # discordant
    b = sum(1 for r in rows if r["triposr_accept"] and not r["hunyuan_accept"])   # tri+ hun-
    c = sum(1 for r in rows if not r["triposr_accept"] and r["hunyuan_accept"])   # tri- hun+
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
        "task": "TASK 28 Part B -- pipeline verifier (identity only) on neutral renders, both backbones",
        "precommitment": PRECOMMIT,
        "generated": _dt.datetime.now().isoformat(timespec="seconds"),
        "commit": _commit(),
        "model_id": V.MODEL_ID,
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
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("\n=== PART B SUMMARY ===")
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
    print(f"  item 18 pipe wrench, TripoSR render: {item18['triposr_yn']}  "
          f"raw={item18['triposr_raw']!r}")
    print(f"\n[verifier_neutral] wrote {out_dir}/{{verdicts.csv,meta.json,montages/}}")


if __name__ == "__main__":
    main()

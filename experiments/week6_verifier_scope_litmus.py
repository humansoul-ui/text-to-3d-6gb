"""Week-6 litmus for the verifier attribute-scope fix (pipeline/verifier/verify.py):
attributes are now read from the RAW user prompt, not the refiner's enriched
sentence. Method-chapter design: the MLLM compares the render against *the
user's original sentence*.

This is the FAST regression path (chosen over an 8x full-pipeline re-run): it
imports the ACTUAL production verify() and replays it over the renders already
on disk from the week-5 closed-form-identity sweep (run 20260829-130718, the
8-prompt sample in CLAUDE.md's "First-attempt Accept rate" table). Only the
verifier is re-executed; stages (1)-(5) are not, so the render inputs are
byte-identical to week 5 and any verdict change is purely the attribute-scope
fix.

    envs/mllm/bin/python experiments/week6_verifier_scope_litmus.py

For each prompt it prints the week-5 FINAL verdict vs the new verdict, and
flags:
  * the 7 week-5 accepts must still accept (no regression), and
  * whether "a metal wall clock" flips reject -> accept (week 5 it was rejected
    only because the refiner added "convex glass face" and the verifier then
    asked "glass wall clock?" -> "No").
Plus one extra case that actually exercises the new PATTERNS category
(raw prompt contains "floral").

Model loads once; ~10-40s per case. ~3.1GB reserved peak (isolated stage).
"""

import datetime as _dt
import json
import os
import sys
import time

import torch
from transformers import AutoProcessor, LlavaOnevisionForConditionalGeneration

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "pipeline", "verifier"))
from verify import MODEL_ID, build_montage, verify  # noqa: E402

BASELINE = os.path.join(PROJECT_ROOT, "results", "baseline")
OUT_DIR = os.path.join(PROJECT_ROOT, "results", "experiments", "week6_verifier_scope")

# The week-5 sweep 20260829-130718 (closed-form identity question). Each run dir
# is a --use-verify-loop run: iter{k}/ holds prompt_refined.txt + renders/, and
# prompt_raw.txt is at the run-dir root. (title, run_dir, iter_idx,
# week5_final_accept).
CASES = [
    ("a red ceramic vase",     "20260829-130718-triposr-a-red-ceramic-vase",     0, True),
    ("a wooden chair",         "20260829-131048-triposr-a-wooden-chair",         0, True),
    ("a decorative wall clock", "20260829-131402-triposr-a-decorative-wall-clock", 0, True),
    ("a mug",                  "20260829-131751-triposr-a-mug",                  0, True),
    ("a teapot",               "20260829-132056-triposr-a-teapot",               0, True),
    ("a blue ceramic teapot",  "20260829-132413-triposr-a-blue-ceramic-teapot",  0, True),
    ("a metal wall clock",     "20260829-132710-triposr-a-metal-wall-clock",     0, False),
    ("a leather chair",        "20260829-133257-triposr-a-leather-chair",        0, True),
]

# Extra: a raw prompt that carries a PATTERNS word (not in the 8-sample set --
# none of those name a pattern). Reuses the week-5 vase renders. No week-5
# baseline verdict to compare -- informational, to confirm the pattern question
# fires and is scored.
PATTERN_CASE = {
    "raw": "a decorative vase with a floral pattern",
    "refined": "A decorative vase with a floral pattern.",
    "renders": os.path.join(BASELINE, "20260828-224927-triposr-prompt", "renders"),
}


def _read(path):
    with open(path, encoding="utf-8") as f:
        return f.read().strip()


def main():
    ts = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    os.makedirs(OUT_DIR, exist_ok=True)
    logf = open(os.path.join(OUT_DIR, f"{ts}_scope_litmus.txt"), "w", encoding="utf-8")

    def out(s=""):
        print(s)
        logf.write(s + "\n")
        logf.flush()

    out(f"week-6 verifier attribute-scope litmus -- {ts}")
    out(f"model: {MODEL_ID}")
    if not os.path.isdir(MODEL_ID) or not torch.cuda.is_available():
        out("FAIL: model dir missing or CUDA unavailable")
        return 1

    torch.cuda.reset_peak_memory_stats()
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = LlavaOnevisionForConditionalGeneration.from_pretrained(
        MODEL_ID, dtype=torch.float16).to("cuda")
    model.eval()
    out(f"loaded, reserved {torch.cuda.max_memory_reserved() / 1024**2:.0f} MiB\n")

    rows = []
    for raw_title, run_dir, k, w5_accept in CASES:
        rd = os.path.join(BASELINE, run_dir)
        itd = os.path.join(rd, f"iter{k}")
        raw_prompt = _read(os.path.join(rd, "prompt_raw.txt"))
        refined = _read(os.path.join(itd, "prompt_refined.txt"))
        renders = os.path.join(itd, "renders")
        montage, files = build_montage(renders)

        t0 = time.time()
        r = verify(model, processor, montage, refined, raw_prompt)
        dt = time.time() - t0

        rows.append({
            "raw": raw_prompt, "refined": refined, "run_dir": run_dir, "iter": k,
            "week5_final_accept": w5_accept, "new_accept": r["accept"],
            "identity_status": r["identity_status"],
            "attributes": [(a["attr"], a["kind"], a["passed"]) for a in r["attributes"]],
            "reason": r["reason"],
        })

        out("=" * 78)
        out(f"CASE      : {raw_title}   ({run_dir}/iter{k}, {len(files)} views)")
        out(f"raw       : {raw_prompt!r}")
        out(f"refined   : {refined!r}")
        out(f"time      : {dt:.1f}s")
        out(f"identity  : answer {r['identity_answer']!r} -> {r['identity_status']}  "
            f"object={r['object']!r}")
        for a in r["attributes"]:
            out(f"  {a['kind']:8s} '{a['attr']}' -> {a['raw_answer']!r}  "
                f"=> {'PASS' if a['passed'] else 'FAIL'}")
        if not r["attributes"] and r["identity_status"] != "unknown":
            out("  (no colour/material/pattern word in the RAW prompt -> "
                "attribute step skipped)")
        out(f"week-5 FINAL accept : {w5_accept}")
        out(f"NEW accept          : {r['accept']}"
            + ("   <-- FLIPPED" if r["accept"] != w5_accept else ""))
        out(f"reason    : {r['reason']}")
        out("")

    # ---- pattern-coverage extra ----------------------------------------
    out("=" * 78)
    out("EXTRA (PATTERNS coverage -- not in the 8-sample set, no week-5 verdict)")
    montage, files = build_montage(PATTERN_CASE["renders"])
    t0 = time.time()
    rp = verify(model, processor, montage,
                PATTERN_CASE["refined"], PATTERN_CASE["raw"])
    out(f"raw       : {PATTERN_CASE['raw']!r}")
    out(f"refined   : {PATTERN_CASE['refined']!r}")
    out(f"time      : {time.time() - t0:.1f}s")
    out(f"identity  : {rp['identity_status']}  object={rp['object']!r}")
    for a in rp["attributes"]:
        out(f"  {a['kind']:8s} '{a['attr']}' -> {a['raw_answer']!r}  "
            f"=> {'PASS' if a['passed'] else 'FAIL'}")
    pattern_asked = any(a["kind"] == "pattern" for a in rp["attributes"])
    out(f"pattern question fired : {pattern_asked}   (expected: True)")
    out(f"accept    : {rp['accept']}")
    out(f"reason    : {rp['reason']}")
    out("")

    # ---- summary ------------------------------------------------------
    out("=" * 78)
    out(f"VRAM peak reserved : {torch.cuda.max_memory_reserved() / 1024**2:.0f} MiB / 6144")
    w5_accepts = [r for r in rows if r["week5_final_accept"]]
    still_accept = [r for r in w5_accepts if r["new_accept"]]
    mwc = next(r for r in rows if r["raw"] == "a metal wall clock")
    new_total = sum(r["new_accept"] for r in rows)

    out("SUMMARY:")
    for r in rows:
        flag = "  FLIP" if r["new_accept"] != r["week5_final_accept"] else ""
        out(f"  {r['raw']:24s}  week5={r['week5_final_accept']!s:5s} -> "
            f"new={r['new_accept']!s:5s}{flag}")
    out("-" * 78)
    out(f"week-5 accepts that still accept : {len(still_accept)}/{len(w5_accepts)} "
        f"({'OK -- no regression' if len(still_accept) == len(w5_accepts) else 'REGRESSION'})")
    out(f"'a metal wall clock' : week5={mwc['week5_final_accept']} -> "
        f"new={mwc['new_accept']}  "
        f"({'FLIPPED to accept' if mwc['new_accept'] and not mwc['week5_final_accept'] else 'unchanged'})")
    out(f"new accept rate on the 8-sample set : {new_total}/8")
    out(f"PATTERNS question fired on the extra case : {pattern_asked}")

    with open(os.path.join(OUT_DIR, f"{ts}_scope_litmus.json"), "w",
              encoding="utf-8") as f:
        json.dump({"rows": rows, "new_total_accept_8": new_total,
                   "week5_accepts_still_accept": len(still_accept),
                   "week5_accepts_total": len(w5_accepts),
                   "metal_wall_clock_flipped":
                       bool(mwc["new_accept"] and not mwc["week5_final_accept"]),
                   "pattern_question_fired": pattern_asked},
                  f, ensure_ascii=False, indent=2)

    del model
    torch.cuda.empty_cache()
    logf.close()
    no_regression = len(still_accept) == len(w5_accepts)
    return 0 if no_regression else 1


if __name__ == "__main__":
    sys.exit(main())

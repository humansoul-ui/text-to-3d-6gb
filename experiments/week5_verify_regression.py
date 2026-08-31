"""Week-5 regression check for the parse_object() / identity-status fix in
pipeline/verifier/verify.py (option B: no last-token fallback; when the prompt
has no KNOWN_OBJECTS anchor -> identity_status="unknown" -> reject, and the
attribute questions are skipped).

This imports the ACTUAL production verify() from pipeline/verifier/verify.py
(single source of truth -- no re-implementation to drift) and runs it against:
  * the 7 v3 litmus scenarios (must give the SAME verdicts as before -- all
    in-vocabulary, so the fix must not touch them)
  * the week-5 end-to-end "wooden rocking horse" run (accepted -- in vocab)
  * the synthetic out-of-vocab "garden gnome" run (must now reject with
    identity_status="unknown", NOT the old nonsense "expected 'lighting'")

    envs/mllm/bin/python experiments/week5_verify_regression.py

Model loads once; ~10-40s per case depending on attribute-question count.

Week-6 note: verify() gained a `raw_prompt` second arg (attributes are now read
from the raw user prompt, not the refined sentence). The CASES here pass
identity-focused raw prompts so these 9 assertions still test exactly the
parse_object / identity-status behaviour they were written for; the raw-vs-
refined attribute-scope behaviour is covered by
experiments/week6_verifier_scope_litmus.py.
"""

import datetime as _dt
import os
import sys
import time

import torch
from transformers import AutoProcessor, LlavaOnevisionForConditionalGeneration

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "pipeline", "verifier"))
from verify import MODEL_ID, build_montage, verify  # noqa: E402

BASELINE = os.path.join(PROJECT_ROOT, "results", "baseline")
OUT_DIR = os.path.join(PROJECT_ROOT, "results", "experiments", "week5_verifier_litmus")

# refined (English) prompts as the week-3 refiner actually wrote them.
P_VASE = "A decorative vase with a floral pattern."
P_CHAIR = ("A solid wooden chair with a smooth finish, neutral color, and a "
           "simple rectangular shape, centered on a plain background under soft "
           "studio lighting.")
P_CLOCK = ("A vintage brass wall clock with a floral patterned dial and a "
           "polished finish, centered on a neutral background.")
P_MUG = ("A white ceramic mug with a smooth finish, round shape, and a simple "
         "design.")
P_HORSE = ("A natural wood rocking horse with a smooth finish and a simple "
           "rounded handle, centered on a plain neutral background under soft "
           "even studio lighting.")
P_GNOME = ("A green plastic garden gnome with a round head and a small hat, "
           "centered on a plain neutral background under soft even studio "
           "lighting.")

R_VASE = os.path.join(BASELINE, "20260828-224927-triposr-prompt", "renders")
R_CHAIR = os.path.join(BASELINE, "20260828-224046-triposr-a-chair", "renders")
R_CLOCK = os.path.join(BASELINE, "20260828-224741-triposr-a-decorative-wall-clock", "renders")
R_MUG = os.path.join(BASELINE, "20260828-224341-triposr-a-mug", "renders")
R_HORSE = os.path.join(BASELINE, "20260829-110629-triposr-a-wooden-rocking-horse", "renders")
R_GNOME = os.path.join(BASELINE, "20260829-111742-triposr-a-garden-gnome", "iter0", "renders")

# (title, ref_prompt, raw_prompt, renders_dir, want_accept, expect_identity_status)
# raw_prompt is the week-6 second arg to verify() -- the source of attribute
# words. These are kept identity-focused (no refiner-added attributes) so the 9
# assertions still test exactly what they did before the signature change; the
# raw-vs-refined attribute-scope behaviour is exercised separately in
# experiments/week6_verifier_scope_litmus.py.
CASES = [
    ("1. vase (refined) -> vase renders",        P_VASE,  "a decorative vase",  R_VASE,  True,  "pass"),
    ("2. chair (refined) -> chair renders",      P_CHAIR, "a wooden chair",     R_CHAIR, True,  "pass"),
    ("3. wall clock (refined) -> clock renders", P_CLOCK, "a decorative wall clock", R_CLOCK, True,  "pass"),
    ("4. mug (refined) -> mug renders",          P_MUG,   "a mug",              R_MUG,   True,  "pass"),
    ("5. MISMATCH 'a blue chair' -> vase renders",     "a blue chair",       "a blue chair",       R_VASE,  False, "fail"),
    ("6. MISMATCH 'a red ceramic vase' -> chair renders", "a red ceramic vase", "a red ceramic vase", R_CHAIR, False, "fail"),
    ("7. MISMATCH 'a wooden chair' -> clock renders",  "a wooden chair",     "a wooden chair",     R_CLOCK, False, "fail"),
    ("8. E2E horse (refined) -> horse renders",  P_HORSE, "a wooden rocking horse", R_HORSE, True,  "pass"),
    ("9. SYNTHETIC gnome (refined, out-of-vocab) -> gnome renders",
     P_GNOME, "a garden gnome", R_GNOME, False, "unknown"),
]


def main():
    ts = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    os.makedirs(OUT_DIR, exist_ok=True)
    logf = open(os.path.join(OUT_DIR, f"{ts}_regression.txt"), "w", encoding="utf-8")

    def out(s=""):
        print(s)
        logf.write(s + "\n")
        logf.flush()

    out(f"week-5 verify.py regression check -- {ts}")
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
    for title, prompt, raw_prompt, rdir, want_accept, want_status in CASES:
        montage, files = build_montage(rdir)
        t0 = time.time()
        r = verify(model, processor, montage, prompt, raw_prompt)
        dt = time.time() - t0
        verdict_ok = (r["accept"] == want_accept)
        status_ok = (want_status is None or r["identity_status"] == want_status)
        ok = verdict_ok and status_ok
        rows.append((title, ok, want_accept, r["accept"], want_status, r["identity_status"]))

        out("=" * 78)
        out(f"CASE      : {title}")
        out(f"prompt    : {prompt!r}")
        out(f"raw       : {raw_prompt!r}")
        out(f"renders   : {os.path.relpath(rdir, PROJECT_ROOT)}  ({len(files)} views)")
        out(f"time      : {dt:.1f}s")
        out(f"identity  : answer {r['identity_answer']!r}  status={r['identity_status']}  "
            f"object={r['object']!r}")
        for a in r["attributes"]:
            out(f"  {a['kind']:8s} '{a['attr']}' -> {a['raw_answer']!r}  "
                f"=> {'PASS' if a['passed'] else 'FAIL'}")
        out(f"verdict   : accept={r['accept']}  (want {want_accept})   "
            f"[{'OK' if verdict_ok else 'WRONG'}]")
        out(f"status    : {r['identity_status']}  (want {want_status})   "
            f"[{'OK' if status_ok else 'WRONG'}]")
        out(f"reason    : {r['reason']}")
        out("")

    out("=" * 78)
    out(f"VRAM peak reserved : {torch.cuda.max_memory_reserved() / 1024**2:.0f} MiB / 6144")
    out("SUMMARY:")
    n_ok = 0
    for title, ok, wa, ga, ws, gs in rows:
        n_ok += ok
        out(f"  [{'OK ' if ok else 'BAD'}]  accept {ga!s:5s}(want {wa!s:5s})  "
            f"status {gs:8s}(want {ws})  | {title}")
    out("-" * 78)
    out(f"{n_ok}/{len(rows)} cases match expectation "
        f"-> {'REGRESSION-CLEAN + fix confirmed' if n_ok == len(rows) else 'MISMATCH -- inspect above'}")

    del model
    torch.cuda.empty_cache()
    logf.close()
    return 0 if n_ok == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())

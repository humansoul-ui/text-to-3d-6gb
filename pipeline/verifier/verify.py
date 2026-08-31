"""Pipeline stage (6) -- MLLM Verifier (contribution patch: discrete
reject/regenerate loop). Env: envs/mllm (transformers>=4.45, currently 5.15.1).

Model: llava-hf/llava-onevision-qwen2-0.5b-ov-hf, fp16, loaded from the local
path third_party/llava-onevision-qwen2-0.5b-ov-hf/ (manual browser download --
see MODELS.md). Isolated stage: owns the whole 6GB card while it runs.

Design = the "decomposed verifier" validated in week 5
(experiments/week5_mllm_verifier_litmus.py, v3: 7/7 scenarios correct, greedy
byte-identical x3, ~3.1GB reserved peak). The single {"accept": bool, "reason":
str} JSON call was tried first and FAILED -- the 0.5B model rubber-stamped
"accept" for every plausible mismatch. What works instead -- ALL questions are
direct yes/no against the 2x3 montage of the 6 render views:

  (a) IDENTITY -- ONE binary yes/no (week-6, Task 6): "Does the image show a
      <family>? Answer yes or no.", where <family> is the KNOWN_OBJECTS entry
      found in the proxy string by whole-word Python matching (see below). No
      keyword found -> identity_status="unknown" -> conservative reject.
  (b) one ATTRIBUTE yes/no per colour / material / pattern word explicitly
      present in the proxy string, from fixed COLORS/MATERIALS/PATTERNS lists:
      "Does the image show a <attr> <family>? Answer yes or no."
  accept = (identity_status == "pass") AND all(attribute_pass);  reason is
  built HERE in Python, not taken from the model's free text.

Why binary and not N-way multiple choice (week-6 pivot, Task 6): the week-5
identity question was CLOSED-FORM multiple choice -- "Which of these best
matches...: [<all KNOWN_OBJECTS words>, other]?". That worked while
KNOWN_OBJECTS was 7 families, but the Patch #11 sweep needs 16, and at 16
options the 0.5B model's structured N-way decision head COLLAPSES -- it
answers "chair" for almost every render (week5_verify_regression 9/9 -> 5/9,
week6_verifier_scope_litmus 7/7 -> 4/7 on the SAME cached renders; empirical,
gathered on the pre-committed 12-prompt test set, see CLAUDE.md Week 6). The
week-5 discrimination probe had already shown the model's PERCEPTION and its
DIRECT BINARY comparison are both fine at this scale -- only the N-way head
breaks. So KNOWN_OBJECTS is now used ONLY for Python-side whole-word keyword
matching (never shown to the model), and identity is one yes/no like every
attribute question.

Proxy string (week-6 language bridge): identity keyword AND colour/material/
pattern words all come from `raw_prompt` -- the user's English prompt, or, for
a non-English input, stage (1a)'s literal fa->en translation that the
orchestrator passes in. `ref_prompt` (the refined enriched sentence) is kept
only as output metadata now -- it is NOT used to pick the object or the
attributes (the refiner's additions must not be able to cause a reject, and
the enriched sentence is not a reliable identity anchor). A non-English input
with no translation proxy yields no attribute questions and, if it has no
English object keyword either, identity_status="unknown".

Why a montage and not 6 separate <image> tokens: 6 AnyRes images = ~8.9k tokens
-> ~12.8GB reserved on the 6GB card (shared-memory thrash, ~240s/call). One
montage image = ~1 image of tokens, ~3GB, ~12-35s per verify depending on how
many attribute questions the prompt triggers.

CLI:
    verify.py --prompt "<refined English sentence>" --raw-prompt "<proxy string>"
              --renders-dir <dir with view_*.png>
              [--output <verify.json path>]   [--montage-out <png path>]
    --prompt      : stage (1) refined English sentence -- kept only as output
                    metadata (week-6: no longer used to pick object/attributes).
    --raw-prompt  : the proxy string -- the ONLY source of the identity keyword
                    AND the colour / material / pattern words. English raw
                    prompt, or stage (1a)'s fa->en translation for non-English.

Stdout contract (parsed by scripts/run_baseline.py --use-verify-loop):
    [VERIFY] accept=<True|False> reason=<one line, code-built>
    [VRAM] peak_reserved_mb=<float>
    [VRAM] peak_allocated_mb=<float>
    [TIME] stage_seconds=<float>

Always exits 0 on a completed verification (accept or reject). Non-zero exit is
reserved for real errors (model dir missing, no renders, CUDA unavailable).
"""

import argparse
import json
import os
import re
import sys
import time

import torch
from transformers import AutoProcessor, LlavaOnevisionForConditionalGeneration

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
MODEL_ID = os.environ.get(
    "VERIFIER_MODEL_ID",
    os.path.join(PROJECT_ROOT, "third_party", "llava-onevision-qwen2-0.5b-ov-hf"),
)

# The real evaluation object families -- the 16 of the pre-committed Patch #11
# 12-prompt test set (week-5 7 + week-6 table/sofa/bed/plate/bowl/wrench/
# screwdriver/tape measure/candle holder). Used ONLY for whole-word Python
# keyword matching against the proxy string (parse_object) -- NEVER rendered as
# multiple-choice options for the model (see the module docstring: the 16-option
# N-way question collapses the 0.5B model to "chair"). List order here does not
# matter: parse_object tries `_KNOWN_BY_SPECIFICITY` (most words / longest
# first) so "wall clock" always beats "clock". Anything outside this list ->
# identity "unknown" -> conservative reject.
KNOWN_OBJECTS = [
    "wall clock", "tape measure", "candle holder",
    "vase", "chair", "clock", "mug", "teapot", "horse",
    "table", "sofa", "bed", "plate", "bowl", "wrench", "screwdriver",
]
COLORS = {
    "red", "orange", "yellow", "green", "blue", "purple", "violet", "pink",
    "black", "white", "brown", "gray", "grey", "gold", "golden", "silver",
    "beige", "tan", "turquoise", "navy",
}
MATERIALS = {
    "wood", "wooden", "metal", "metallic", "ceramic", "porcelain", "glass",
    "plastic", "brass", "bronze", "steel", "iron", "stone", "marble", "clay",
    "terracotta", "leather", "fabric", "concrete", "aluminium", "aluminum",
    "cast-iron",
}
# Surface pattern / motif -- a third fixed-list attribute category, parallel to
# COLORS / MATERIALS (week-6). Only checked when the RAW user prompt explicitly
# contains one of these words. A pattern the user names that is not in this list
# is simply not verified ("other" = out of scope), exactly as an unlisted colour
# or material would be.
PATTERNS = {"floral", "geometric", "striped", "plain"}

# Identity question -- ONE binary yes/no (week-6, Task 6), same shape as the
# attribute questions. NOT multiple-choice: showing the 0.5B model the full
# KNOWN_OBJECTS list as options collapses it to "chair" (module docstring).
IDENTITY_Q = "Does the image show a {obj}? Answer yes or no."
ATTR_Q = "Does the image show a {attr} {obj}? Answer yes or no."

# Match order = MOST SPECIFIC FIRST (more words, then longer), independent of
# how KNOWN_OBJECTS happens to be written above. This guarantees "wall clock"
# beats "clock", "candle holder" beats any bare word, etc. -- so a reorder or
# a new entry can't silently break precedence (Task 10 pre-check).
_KNOWN_BY_SPECIFICITY = sorted(
    KNOWN_OBJECTS, key=lambda o: (len(o.split()), len(o)), reverse=True
)


def parse_object(text):
    """The KNOWN_OBJECTS entry named in `text` (whole-word match), or None.

    Whole-word (\\b...\\b), not raw substring: KNOWN_OBJECTS includes short
    common words like 'table'/'bed'/'plate', and a raw `"table" in text` would
    match "adjus*table*" -> "an adjustable wrench" would resolve to 'table'.
    Candidates are tried MOST-SPECIFIC-FIRST (`_KNOWN_BY_SPECIFICITY`), so
    "a ... wall clock" -> "wall clock" (never "clock"), while "an alarm clock"
    -> "clock".

    `text` is the proxy string (raw English prompt, or fa->en translation).
    When this returns None the caller sets identity_status='unknown' -> reject,
    and does NOT run attribute questions (unchanged conservative default)."""
    p = text.lower()
    for obj in _KNOWN_BY_SPECIFICITY:
        if re.search(r"\b" + re.escape(obj) + r"\b", p):
            return obj
    return None


def parse_attributes(prompt):
    """Colour / material / pattern words explicitly present in `prompt`, in
    first-seen order. `prompt` is the RAW user prompt (week-6): the refiner's
    additions must not be verified."""
    toks = re.findall(r"[a-z]+", prompt.lower())
    seen, colors, mats, patterns = set(), [], [], []
    for t in toks:
        if t in seen:
            continue
        seen.add(t)
        if t in COLORS:
            colors.append(t)
        elif t in MATERIALS:
            mats.append(t)
        elif t in PATTERNS:
            patterns.append(t)
    return colors, mats, patterns


def yn(answer):
    """True=yes, False=no, None=unparseable."""
    a = answer.strip().lower()
    if a.startswith("yes") or re.match(r"^(sure|correct|it (is|does))\b", a):
        return True
    if a.startswith("no") or "not " in a[:12] or a.startswith("n,"):
        return False
    if "yes" in a and "no" not in a:
        return True
    if "no" in a and "yes" not in a:
        return False
    return None


def build_montage(renders_dir, cols=3, rows=2, n_max=6):
    from PIL import Image

    files = sorted(f for f in os.listdir(renders_dir)
                   if f.lower().endswith(".png"))[:n_max]
    if not files:
        raise SystemExit(f"[VERIFY] no view_*.png found in {renders_dir}")
    cells = [Image.open(os.path.join(renders_dir, f)).convert("RGB") for f in files]
    w, h = cells[0].size
    montage = Image.new("RGB", (cols * w, rows * h), (255, 255, 255))
    for i, cell in enumerate(cells):
        montage.paste(cell, ((i % cols) * w, (i // cols) * h))
    return montage, files


def ask(model, processor, montage, question, max_new_tokens):
    conversation = [{"role": "user", "content": [
        {"type": "image"}, {"type": "text", "text": question}]}]
    chat_text = processor.apply_chat_template(conversation, add_generation_prompt=True)
    inputs = processor(images=[montage], text=chat_text, return_tensors="pt").to(
        model.device, torch.float16
    )
    in_len = inputs["input_ids"].shape[1]
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens,
                             do_sample=False, num_beams=1)
    return processor.decode(out[0][in_len:], skip_special_tokens=True).strip()


def _attr_kind(attr):
    if attr in COLORS:
        return "color"
    if attr in MATERIALS:
        return "material"
    return "pattern"


def verify(model, processor, montage, ref_prompt, raw_prompt):
    """Decomposed verifier -- identity + attributes, verdict assembled in Python.

    identity_status:
      "pass"     -- the proxy names a KNOWN_OBJECTS family AND the model answers
                    "yes" to "Does the image show a <family>?"
      "fail"     -- the proxy names a family, model answers "no" (or unparseable)
      "unknown"  -- the proxy names no KNOWN_OBJECTS family. Conservative
                    default: reject, and skip the attribute questions.

    Week-6 (Task 6): identity is ONE binary yes/no, not an N-way multiple choice
    over KNOWN_OBJECTS -- the 16-option list collapsed the 0.5B model to "chair"
    (module docstring). KNOWN_OBJECTS is used only for `parse_object`'s
    whole-word keyword match, never shown to the model.

    `raw_prompt` = the proxy string: source of BOTH the identity keyword and the
    colour/material/pattern words. `ref_prompt` (refined sentence) is output
    metadata only now."""
    expected = parse_object(raw_prompt)     # KNOWN_OBJECTS entry in the proxy, or None

    if expected is None:
        identity_status = "unknown"
        id_ans = ""
    else:
        id_ans = ask(model, processor, montage, IDENTITY_Q.format(obj=expected), 8)
        identity_status = "pass" if yn(id_ans) is True else "fail"

    attrs = []  # dict per attribute -- NOT collected when identity is unknown
    if identity_status != "unknown":
        colors, mats, patterns = parse_attributes(raw_prompt)   # proxy string
        for attr in colors + mats + patterns:
            raw = ask(model, processor, montage,
                      ATTR_Q.format(attr=attr, obj=expected), 8)
            v = yn(raw)
            attrs.append({
                "kind": _attr_kind(attr),
                "attr": attr, "raw_answer": raw, "yn": v, "passed": v is True,
            })

    attribute_pass = all(a["passed"] for a in attrs)
    accept = (identity_status == "pass") and attribute_pass

    if identity_status == "unknown":
        bits = [f"identity: unknown (no KNOWN_OBJECTS family in proxy "
                f"{raw_prompt!r}) -- defaulting to reject"]
    else:
        bits = [f"identity: {identity_status} "
                f"(asked '{expected}?' -> {id_ans!r})"]
    for a in attrs:
        bits.append(f"{a['kind']}: {'pass' if a['passed'] else 'fail'} "
                    f"(asked '{a['attr']} {expected}?' -> {a['raw_answer']!r})")
    if identity_status == "unknown":
        bits.append("attributes: not checked (identity unknown)")
    elif not attrs:
        bits.append("attributes: none stated in proxy -> skipped")
    reason = " | ".join(bits)

    return {
        "accept": bool(accept), "reason": reason, "object": expected,
        "identity_answer": id_ans, "identity_picked": expected,
        "identity_status": identity_status,
        "identity_pass": identity_status == "pass",   # convenience for consumers
        "attributes": attrs, "attribute_pass": bool(attribute_pass),
        "prompt": ref_prompt, "raw_prompt": raw_prompt,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", required=True,
                    help="Refined English sentence from stage (1). Output "
                         "metadata only (week-6 Task 6: NOT used to pick the "
                         "object or the attributes).")
    ap.add_argument("--raw-prompt", required=True,
                    help="The proxy string: the ONLY source of the identity "
                         "keyword and the colour/material/pattern words. The "
                         "user's English prompt, or stage (1a)'s fa->en "
                         "translation for a non-English input.")
    ap.add_argument("--renders-dir", required=True,
                    help="Directory holding the stage (5) view_*.png renders.")
    ap.add_argument("--output", help="Where to write verify.json "
                                     "(default: <renders-dir>/../verify.json).")
    ap.add_argument("--montage-out", help="Optional: also save the 2x3 montage PNG.")
    args = ap.parse_args()

    t0 = time.time()
    print(f"[VERIFY] model: {MODEL_ID}")
    if not os.path.isdir(MODEL_ID):
        raise SystemExit(f"[VERIFY] model dir missing: {MODEL_ID} -- see MODELS.md "
                         f"(manual browser download).")
    if not torch.cuda.is_available():
        raise SystemExit("[VERIFY] torch.cuda.is_available() is False")
    if not os.path.isdir(args.renders_dir):
        raise SystemExit(f"[VERIFY] renders dir not found: {args.renders_dir}")

    out_path = args.output or os.path.join(
        os.path.dirname(os.path.abspath(args.renders_dir)), "verify.json")

    print("[VERIFY] VRAM estimate: LLaVA-OneVision-0.5B fp16 ~3.1GB reserved peak "
          "(measured, isolated stage, 2x3 montage input), 6144 MiB card")

    torch.cuda.reset_peak_memory_stats()
    montage, files = build_montage(args.renders_dir)
    if args.montage_out:
        montage.save(args.montage_out)

    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = LlavaOnevisionForConditionalGeneration.from_pretrained(
        MODEL_ID, dtype=torch.float16
    ).to("cuda")
    model.eval()

    res = verify(model, processor, montage, args.prompt, args.raw_prompt)
    res["n_views"] = len(files)
    res["views"] = files

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    print(f"[VERIFY] refined  : {args.prompt}  (metadata only)")
    print(f"[VERIFY] proxy    : {args.raw_prompt}")
    if res["object"] is None:
        print(f"[VERIFY] identity : no KNOWN_OBJECTS keyword in proxy => UNKNOWN")
    else:
        print(f"[VERIFY] identity : keyword {res['object']!r}  "
              f"asked 'Does the image show a {res['object']}?' -> "
              f"{res['identity_answer']!r}  => {res['identity_status'].upper()}")
    for a in res["attributes"]:
        print(f"[VERIFY] {a['kind']:8s} '{a['attr']}' -> {a['raw_answer']!r}  "
              f"=> {'PASS' if a['passed'] else 'FAIL'}")
    if not res["attributes"]:
        if res["identity_status"] == "unknown":
            print("[VERIFY] attribute questions skipped (identity unknown)")
        else:
            print("[VERIFY] no colour/material/pattern attribute in raw prompt "
                  "-> attribute step skipped")
    print(f"[VERIFY] wrote    : {out_path}")
    # the contract line run_baseline.py parses:
    print(f"[VERIFY] accept={res['accept']} reason={res['reason']}")

    reserved = torch.cuda.max_memory_reserved() / 1024 ** 2
    alloc = torch.cuda.max_memory_allocated() / 1024 ** 2
    print(f"[VRAM] peak_reserved_mb={reserved:.1f}")
    print(f"[VRAM] peak_allocated_mb={alloc:.1f}")
    print(f"[TIME] stage_seconds={time.time() - t0:.1f}")

    del model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

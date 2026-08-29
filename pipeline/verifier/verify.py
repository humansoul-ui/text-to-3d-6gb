"""Pipeline stage (6) -- MLLM Verifier (contribution patch: discrete
reject/regenerate loop). Env: envs/mllm (transformers>=4.45, currently 5.15.1).

Model: llava-hf/llava-onevision-qwen2-0.5b-ov-hf, fp16, loaded from the local
path third_party/llava-onevision-qwen2-0.5b-ov-hf/ (manual browser download --
see MODELS.md). Isolated stage: owns the whole 6GB card while it runs.

Design = the "decomposed verifier" validated in week 5
(experiments/week5_mllm_verifier_litmus.py, v3: 7/7 scenarios correct, greedy
byte-identical x3, ~3.1GB reserved peak). The single {"accept": bool, "reason":
str} JSON call was tried first and FAILED -- the 0.5B model rubber-stamped
"accept" for every plausible mismatch. What works instead:

  (a) IDENTITY question on a 2x3 montage of the 6 render views -- CLOSED-FORM:
      "Which of these best matches the object in the image: [<KNOWN_OBJECTS>,
      other]? Answer with exactly one word from this list." -> compare the
      picked word against the object family parsed from --prompt (the refined
      English sentence stage (1) produced). The earlier OPEN form ("what single
      object is shown?") too often came back "Yes" on the 0.5B model, which then
      defaulted to reject for no real reason (week-5 follow-up).
  (b) one ATTRIBUTE yes/no question per colour / material word explicitly
      present in --prompt: "Does the image show a <attr> <object>? Answer yes
      or no."
  accept = (identity_status == "pass") AND all(attribute_pass);  reason is
  built HERE in Python, not taken from the model's free text.

Why a montage and not 6 separate <image> tokens: 6 AnyRes images = ~8.9k tokens
-> ~12.8GB reserved on the 6GB card (shared-memory thrash, ~240s/call). One
montage image = ~1 image of tokens, ~3GB, ~12-35s per verify depending on how
many attribute questions the prompt triggers.

CLI:
    verify.py --prompt "<refined English sentence>" --renders-dir <dir with view_*.png>
              [--output <verify.json path>]   [--montage-out <png path>]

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

# The real evaluation object families (week 6-7). Deliberately NOT padded with
# one-off / synthetic test objects -- anything outside this list legitimately
# resolves to identity_status="unknown". Multi-word entries first so
# "wall clock" wins over "clock" when matched as a substring of the lower-cased
# refined prompt; the LAST word is both the head noun checked against the
# identity answer and the closed-form choice shown to the model.
KNOWN_OBJECTS = [
    "wall clock", "vase", "chair", "clock", "mug", "teapot", "horse",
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

# Closed-form identity question (week-5 follow-up). The open question
# ("What single object is shown?") too often came back "Yes" on the 0.5B model
# -- a non-answer that then defaulted to reject and depressed the first-attempt
# Accept rate for no real reason. Forcing a pick from KNOWN_OBJECTS + "other"
# uses the same recipe that made the yes/no attribute questions reliable.
IDENTITY_CHOICES = sorted({o.split()[-1] for o in KNOWN_OBJECTS})
IDENTITY_Q = ("Which of these best matches the object in the image: ["
              + ", ".join(IDENTITY_CHOICES)
              + ", other]? Answer with exactly one word from this list.")
ATTR_Q = "Does the image show a {attr} {obj}? Answer yes or no."


def parse_object(text):
    """The KNOWN_OBJECTS entry named in `text`, or None.

    NO last-token fallback: every refiner sentence ends "...under soft even
    studio lighting.", so a trailing-token fallback always resolved to
    'lighting' for any object outside KNOWN_OBJECTS and made stage (6) reject
    it for a nonsense reason (week-5 bug). When this returns None the caller
    treats identity as 'unknown' -> reject, and does NOT run attribute
    questions. KNOWN_OBJECTS is deliberately scoped to the real evaluation
    object families (week 6-7), not padded with one-off test cases."""
    p = text.lower()
    for obj in KNOWN_OBJECTS:
        if obj in p:
            return obj
    return None


def parse_attributes(prompt):
    toks = re.findall(r"[a-z]+", prompt.lower())
    seen, colors, mats = set(), [], []
    for t in toks:
        if t in seen:
            continue
        seen.add(t)
        if t in COLORS:
            colors.append(t)
        elif t in MATERIALS:
            mats.append(t)
    return colors, mats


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


def _pick_choice(id_ans):
    """Which IDENTITY_CHOICES word the model picked from the closed-form list,
    or None (it answered 'other', 'Yes', or anything off-list)."""
    words = re.findall(r"[a-z]+", id_ans.lower())
    return next((c for c in IDENTITY_CHOICES if c in words), None)


def verify(model, processor, montage, ref_prompt):
    """Decomposed verifier. identity_status is one of:
      "pass"     -- prompt names a known object AND the model picked its family
      "fail"     -- prompt names a known object, model picked a DIFFERENT family
      "unknown"  -- prompt has no known object anchor, or the model picked
                    "other" / gave a non-answer. Conservative default: reject,
                    and skip the attribute questions (identity already failed).

    The identity question is closed-form (IDENTITY_Q: pick one of
    IDENTITY_CHOICES + "other"). The open "what object is this?" form too often
    returned "Yes" on the 0.5B model."""
    expected = parse_object(ref_prompt)          # str (KNOWN_OBJECTS entry) or None

    id_ans = ask(model, processor, montage, IDENTITY_Q, 8)
    picked = _pick_choice(id_ans)                # IDENTITY_CHOICES word or None

    if expected is None or picked is None:
        identity_status = "unknown"
    elif expected.split()[-1] == picked:
        identity_status = "pass"
    else:
        identity_status = "fail"

    attrs = []  # dict per attribute -- NOT collected when identity is unknown
    if identity_status != "unknown":
        colors, mats = parse_attributes(ref_prompt)
        for attr in colors + mats:
            raw = ask(model, processor, montage,
                      ATTR_Q.format(attr=attr, obj=expected), 8)
            v = yn(raw)
            attrs.append({
                "kind": "color" if attr in COLORS else "material",
                "attr": attr, "raw_answer": raw, "yn": v, "passed": v is True,
            })

    attribute_pass = all(a["passed"] for a in attrs)
    accept = (identity_status == "pass") and attribute_pass

    if identity_status == "unknown":
        bits = [f"identity: unknown (model picked {id_ans!r}, not a known "
                f"family) -- defaulting to reject"]
    else:
        bits = [f"identity: {identity_status} "
                f"(picked {picked!r} vs expected {expected!r})"]
    for a in attrs:
        bits.append(f"{a['kind']}: {'pass' if a['passed'] else 'fail'} "
                    f"(asked '{a['attr']} {expected}?' -> {a['raw_answer']!r})")
    if identity_status == "unknown":
        bits.append("attributes: not checked (identity unknown)")
    elif not attrs:
        bits.append("attributes: none stated in prompt -> skipped")
    reason = " | ".join(bits)

    return {
        "accept": bool(accept), "reason": reason, "object": expected,
        "identity_answer": id_ans, "identity_picked": picked,
        "identity_status": identity_status,
        "identity_pass": identity_status == "pass",   # convenience for consumers
        "attributes": attrs, "attribute_pass": bool(attribute_pass),
        "prompt": ref_prompt,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", required=True,
                    help="Refined English sentence from stage (1).")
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

    res = verify(model, processor, montage, args.prompt)
    res["n_views"] = len(files)
    res["views"] = files

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    print(f"[VERIFY] prompt   : {args.prompt}")
    print(f"[VERIFY] object   : expected {res['object']!r}   "
          f"raw answer {res['identity_answer']!r} -> picked {res['identity_picked']!r}  "
          f"=> {res['identity_status'].upper()}")
    for a in res["attributes"]:
        print(f"[VERIFY] {a['kind']:8s} '{a['attr']}' -> {a['raw_answer']!r}  "
              f"=> {'PASS' if a['passed'] else 'FAIL'}")
    if not res["attributes"]:
        if res["identity_status"] == "unknown":
            print("[VERIFY] attribute questions skipped (identity unknown)")
        else:
            print("[VERIFY] no colour/material attribute stated -> attribute step skipped")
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

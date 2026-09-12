"""Pipeline stage (1) -- LLM Prompt Refiner (contribution patch #3).

Env: envs/refiner  (torch==2.13.0+cu130, transformers==5.15.1) -- isolated venv,
built to the same "one throwaway venv per stage" pattern as envs/mask, so this
stage owns the whole 6GB card while it runs (never concurrent with SD-Turbo).

Model: Qwen/Qwen3-1.7B, loaded in fp16 on the GPU. NO bitsandbytes, NO
quantisation -- fp16 weights are ~4.06GB (2 safetensors shards, 3.44 + 0.62 GB),
plus a small KV cache / activations, so the isolated-stage peak is ~3.4GB
(measured), comfortably under the GTX 1660Ti's 6144 MiB. Weights are placed
manually under third_party/Qwen3-1.7B/ (see MODELS.md) because large HF CDN
downloads fail from inside this sandbox on this machine.

Two-stage flow (week 3):
  (1a) if the raw prompt contains Persian/Arabic script, first do a SEPARATE
       translation-only pass -- Qwen3-1.7B with system_prompt_translate.txt,
       literal fa->en of the noun phrase, NO enrichment. Qwen3-1.7B enriches
       English well but mistranslates less-common Persian objects when asked to
       do both at once (e.g. "آچار فرانسه" -> "French croissant"); splitting the
       job fixes most of that.
  (1b) enrichment pass -- Qwen3-1.7B with system_prompt.txt on the English text
       (translated, or the raw prompt if it was already English).
Both passes reuse the same already-loaded model -- no extra venv, no extra
download, just two sequential generate() calls.

CPU escape hatch: --device cpu loads the model in fp32 on the CPU. This stage has
no real-time budget (unlike SD-Turbo / TripoSR), so CPU is an acceptable fallback
if the 1660Ti ever misbehaves in fp16 the way it did with SD-Turbo in week 1.
Precision fallback is an architectural decision -- do not switch the pipeline
default to CPU without sign-off; this flag just makes it a one-liner.

Decoding (both passes): greedy (do_sample=False, num_beams=1) + repetition_penalty
=1.2. Not for creativity -- for reproducibility. repetition_penalty is a
deterministic logit transform (no sampling), added to curb greedy stutters like
"wooden wooden box"; same raw prompt in -> byte-identical sentence out (test (b)).

Defensive fallback: the checks (empty / too short / refusal / no Latin letters /
degenerate word repetition) run on BOTH passes. If the translation pass produces
junk, this stage writes the RAW prompt verbatim and stops there -- it never feeds
a broken translation into enrichment. On any fallback it prints "[REFINER] WARN
..." and still exits 0. The refiner must never break the pipeline.

Verify-loop revise mode (week 5, Patch #3 x MLLM feedback loop): when
scripts/run_baseline.py --use-verify-loop reruns this stage for iteration >0 it
passes --feedback "<verifier rejection reason>" --prev-prompt "<the refined
sentence that was rejected>". That swaps the enrichment pass for a single REVISE
pass (system_prompt_revise.txt) which rewrites --prev-prompt to fix the stated
problem WITHOUT changing the object identity. Translation pass, decoding, and the
defensive fallback are unchanged, except a junk revision falls back to
--prev-prompt (not the raw prompt). Still exits 0 on any fallback.

CLI:
    single:  refine.py --prompt "..." --output path/to/refined_prompt.txt
             [--feedback "..." --prev-prompt "..."]   (revise mode; both or neither)
    batch :  refine.py --batch-in prompts.txt --batch-out out.jsonl
             (one raw prompt per non-empty line; model loads once)

Stdout contract (parsed by scripts/run_baseline.py):
    [VRAM] peak_reserved_mb=<float>
    [VRAM] peak_allocated_mb=<float>
    [TIME] stage_seconds=<float>
"""

import argparse
import json
import os
import re
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from repetition_check import degenerate_word_repetition

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))

# Manually-placed weights (MODELS.md). Env var override for flexibility / future
# switch to the automatic HF path if the CDN ever becomes reachable here.
MODEL_ID = os.environ.get(
    "REFINER_MODEL_ID",
    os.path.join(PROJECT_ROOT, "third_party", "Qwen3-1.7B"),
)
SYSTEM_PROMPT_PATH = os.path.join(HERE, "system_prompt.txt")
SYSTEM_PROMPT_TRANSLATE_PATH = os.path.join(HERE, "system_prompt_translate.txt")
SYSTEM_PROMPT_REVISE_PATH = os.path.join(HERE, "system_prompt_revise.txt")

MAX_NEW_TOKENS_DEFAULT = 64
TRANSLATE_MAX_NEW_TOKENS = 24
MIN_CHARS = 12
MIN_WORDS = 4
_REFUSAL_RE = re.compile(
    r"\b(i\s+(can'?t|cannot|will\s+not|won'?t)|i'?m\s+sorry|i\s+am\s+sorry|"
    r"as\s+an\s+ai|cannot\s+assist|can'?t\s+help|i\s+am\s+unable|i'?m\s+unable)\b",
    re.IGNORECASE,
)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_LATIN_RE = re.compile(r"[A-Za-z]")
# Arabic + Arabic Supplement + Extended-A + presentation forms -> covers Persian.
_PERSIAN_RE = re.compile(r"[؀-ۿݐ-ݿࢠ-ࣿﭐ-﷿ﹰ-﻿]")


def needs_translation(text):
    return bool(_PERSIAN_RE.search(text))


def _vram_estimate_line():
    return ("[REFINER] VRAM estimate: Qwen3-1.7B fp16 ~3.4GB peak (measured), "
            "isolated stage, 6144 MiB card")


def load_model(device):
    if not os.path.isdir(MODEL_ID) and os.sep in MODEL_ID:
        raise SystemExit(
            f"[REFINER] model dir not found: {MODEL_ID}\n"
            f"          Place Qwen/Qwen3-1.7B there manually -- see MODELS.md.\n"
            f"          (or set REFINER_MODEL_ID to a HF repo id / other path)"
        )
    dtype = torch.float16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=dtype)
    model.to(device)
    model.eval()
    return tok, model


def _clean(text):
    """Model output -> the single candidate line (no fallback decision here)."""
    text = _THINK_RE.sub(" ", text)
    text = text.replace("<think>", " ").replace("</think>", " ")
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text).strip()
    for line in text.splitlines():
        if line.strip():
            text = line.strip()
            break
    else:
        text = ""
    if len(text) >= 2 and text[0] in "\"'“”«" and text[-1] in "\"'“”»":
        text = text[1:-1].strip()
    text = re.sub(r"\s+", " ", text)
    return text


def _generate(tok, model, system_prompt, user_text, max_new_tokens):
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_text},
    ]
    text = tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=False,   # Qwen3 hybrid-reasoning OFF: no <think> trace
    )
    enc = tok(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,          # greedy (deterministic)
            num_beams=1,
            temperature=None, top_p=None, top_k=None,
            repetition_penalty=1.2,   # deterministic logit transform, not sampling
            pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
        )
    return _clean(tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True))


def _translation_fallback_reason(candidate):
    """Lighter than enrichment: a translation may legitimately be 2 words."""
    if not candidate:
        return "empty output"
    if len(candidate) < 2:
        return "too short"
    if not _LATIN_RE.search(candidate):
        return "no Latin letters (translation did not happen)"
    if _PERSIAN_RE.search(candidate):
        return "still contains Persian script"
    if _REFUSAL_RE.search(candidate):
        return "looks like a refusal"
    rep = degenerate_word_repetition(candidate)
    if rep is not None:
        return f"degenerate repetition ({rep})"
    return None


def _enrichment_fallback_reason(candidate):
    if not candidate:
        return "empty output"
    if len(candidate) < MIN_CHARS:
        return f"too short ({len(candidate)} chars < {MIN_CHARS})"
    if len(candidate.split()) < MIN_WORDS:
        return f"too few words ({len(candidate.split())} < {MIN_WORDS})"
    if not _LATIN_RE.search(candidate):
        return "no Latin letters (not English)"
    if _REFUSAL_RE.search(candidate):
        return "looks like a refusal"
    rep = degenerate_word_repetition(candidate)
    if rep is not None:
        return f"degenerate repetition ({rep})"
    return None


def _revise_user_text(src, prev_prompt, feedback):
    return (
        f"Original request: {src}\n"
        f"Previous sentence: {prev_prompt}\n"
        f"Inspector problem: {feedback}\n"
        f"Write the improved sentence:"
    )


# --- Translation-fidelity self-check (Patch #3 refinement, Task 9) -----------
# ONE extra greedy Qwen3-1.7B call after Stage-1 (1a): does the English
# translation preserve the main object/concept of the raw Persian text?
# Motivation: when (1a) mistranslates onto ANOTHER in-vocabulary object
# ("مبل تک‌نفره" -> "a single bed"), nothing downstream can catch it -- identity
# ground truth is derived from the same (wrong) translation. This is an
# independent object-level check on that translation.
#
# NOT wired into run_baseline.py -- integration is deferred to the adoption
# call (see experiments/translation_fidelity_litmus.py + CLAUDE.md).

# Parse Yes/No exactly as verify.py's yn() does for COLORS/MATERIALS/PATTERNS.
_YESNO_YES_RE = re.compile(r"^(sure|correct|it (is|does))\b")


def _parse_yes_no(answer):
    """True=yes, False=no, None=unparseable -- mirror of verify.py:yn()."""
    a = (answer or "").strip().lower()
    if a.startswith("yes") or _YESNO_YES_RE.match(a):
        return True
    if a.startswith("no") or "not " in a[:12] or a.startswith("n,"):
        return False
    if "yes" in a and "no" not in a:
        return True
    if "no" in a and "yes" not in a:
        return False
    return None


_FIDELITY_SYSTEM = (
    "You are a bilingual Persian-English translation checker. You are given an "
    "original Persian phrase naming one physical object and its English "
    "translation. Judge only whether the MAIN OBJECT / CONCEPT is preserved "
    "(ignore missing adjectives). Start your answer with exactly 'Yes' or 'No'."
)


def _fidelity_user_text(raw_prompt, translation):
    return (
        f"Original (Persian): {raw_prompt}\n"
        f"English translation: {translation}\n"
        "Does this translation correctly preserve the main object/concept from "
        "the original? Answer Yes or No only."
    )


def translation_fidelity_check(tok, model, raw_prompt, translation,
                               max_new_tokens=32):
    """One greedy Qwen3-1.7B call (same decoding as the rest of the refiner:
    greedy, repetition_penalty=1.2, enable_thinking=False).

    Returns a dict:
      reliable   -- True (model says Yes) / False (No) / None (unparseable)
      raw_answer -- the model's raw first-line output (its reasoning text, if any)
    """
    raw = _generate(tok, model, _FIDELITY_SYSTEM,
                    _fidelity_user_text(raw_prompt, translation), max_new_tokens)
    return {"reliable": _parse_yes_no(raw), "raw_answer": raw}


def refine_one(tok, model, sys_enrich, sys_translate, raw_prompt, max_new_tokens,
               sys_revise=None, feedback=None, prev_prompt=None,
               force_translation=False):
    """Returns (final_text, is_fallback, reason_or_None, candidate, translation).

    translation is the fa->en intermediate (None if the prompt was already
    English).

    Normal mode (feedback is None): translate-if-needed -> enrichment pass.
    On fallback, final_text is the RAW prompt verbatim.

    Revise mode (feedback + prev_prompt given, verify-loop iteration >0):
    translate-if-needed -> a single REVISE pass (sys_revise) that rewrites
    prev_prompt to fix the inspector's `feedback`. On fallback, final_text is
    PREV_PROMPT verbatim (the last usable refined sentence), not the raw prompt,
    so a junk revision can never regress the loop below iteration 0.

    force_translation (Task 35, --force-translation): run the stage-1a
    translation pass even when needs_translation() (Persian-script only)
    returns False. needs_translation() itself is NOT touched -- it is part of
    the system that produced every existing EN/FA result. This lets a
    Latin-script, non-Persian, non-English input (e.g. French, Task 35's G3
    control) get the same translate-then-enrich treatment Persian gets,
    without changing what "needs_translation" means for any existing input.
    """
    translation = None
    src = raw_prompt

    if needs_translation(raw_prompt) or force_translation:
        en = _generate(tok, model, sys_translate, raw_prompt, TRANSLATE_MAX_NEW_TOKENS)
        translation = en
        t_reason = _translation_fallback_reason(en)
        if t_reason is not None:
            fb = prev_prompt if feedback is not None else raw_prompt
            return fb, True, f"translation stage: {t_reason}", en, translation
        src = en

    if feedback is not None:
        cand = _generate(tok, model, sys_revise,
                         _revise_user_text(src, prev_prompt, feedback), max_new_tokens)
        r_reason = _enrichment_fallback_reason(cand)   # same quality bar
        if r_reason is not None:
            return prev_prompt, True, f"revise stage: {r_reason}", cand, translation
        return cand, False, None, cand, translation

    cand = _generate(tok, model, sys_enrich, src, max_new_tokens)
    e_reason = _enrichment_fallback_reason(cand)
    if e_reason is not None:
        return raw_prompt, True, f"enrichment stage: {e_reason}", cand, translation
    return cand, False, None, cand, translation


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", help="Single raw user prompt (Persian or English).")
    ap.add_argument("--output", help="Where to write the single refined sentence.")
    ap.add_argument("--batch-in", help="File: one raw prompt per non-empty line.")
    ap.add_argument("--batch-out", help="JSONL out: {raw, refined, translation, fallback, reason}.")
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS_DEFAULT)
    ap.add_argument("--feedback",
                    help="MLLM-verifier rejection reason (verify-loop iteration "
                         ">0). Switches the enrichment pass to a REVISE pass that "
                         "rewrites --prev-prompt to fix this problem. Requires "
                         "--prev-prompt. Single mode only.")
    ap.add_argument("--prev-prompt",
                    help="The refined sentence from the previous verify-loop "
                         "iteration (the one the verifier rejected). Required "
                         "with --feedback.")
    ap.add_argument("--translation-output",
                    help="Single mode only. If the fa->en translation pass (1a) "
                         "runs (non-English input), also write its LITERAL "
                         "output here -- the same string reported as "
                         "'[REFINER] translated:' / the batch 'translation' "
                         "field. Downstream (verify.py) uses this as the "
                         "English proxy for COLORS/MATERIALS/PATTERNS keyword "
                         "matching. NOT written when the input is already "
                         "English (the caller then keeps the original text as "
                         "the proxy).")
    ap.add_argument("--force-translation", action="store_true",
                    help="Task 35 (G3 language control): run the stage-1a "
                         "translation pass even though needs_translation() "
                         "(Persian-script detection only) returns False for "
                         "this input. Does NOT change needs_translation() or "
                         "its behaviour for any other input -- Persian/English "
                         "runs are byte-for-byte unaffected when this flag is "
                         "absent. Intended for a Latin-script non-English "
                         "control language (e.g. French) where uniform "
                         "treatment across all items matters more than "
                         "per-item script sniffing.")
    args = ap.parse_args()

    single = bool(args.prompt is not None and args.output)
    batch = bool(args.batch_in and args.batch_out)
    if single == batch:
        raise SystemExit("Use EITHER --prompt/--output OR --batch-in/--batch-out.")
    if (args.feedback is None) != (args.prev_prompt is None):
        raise SystemExit("--feedback and --prev-prompt must be given together.")
    if args.feedback is not None and not single:
        raise SystemExit("--feedback / --prev-prompt are single-mode only.")

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("[REFINER] WARN cuda requested but unavailable -> falling back to CPU",
              file=sys.stderr)
        device = "cpu"

    print(_vram_estimate_line())
    with open(SYSTEM_PROMPT_PATH, encoding="utf-8") as f:
        sys_enrich = f.read().strip()
    with open(SYSTEM_PROMPT_TRANSLATE_PATH, encoding="utf-8") as f:
        sys_translate = f.read().strip()
    with open(SYSTEM_PROMPT_REVISE_PATH, encoding="utf-8") as f:
        sys_revise = f.read().strip()

    t0 = time.time()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    tok, model = load_model(device)

    if single:
        revise = args.feedback is not None
        final, is_fb, reason, cand, tr = refine_one(
            tok, model, sys_enrich, sys_translate, args.prompt, args.max_new_tokens,
            sys_revise=sys_revise,
            feedback=args.feedback, prev_prompt=args.prev_prompt,
            force_translation=args.force_translation,
        )
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(final + "\n")
        # Language bridge (Task 3): expose the literal fa->en translation so the
        # verifier can keyword-match English COLORS/MATERIALS/PATTERNS against it
        # instead of against the (non-English) raw prompt. Only when 1a actually
        # ran -- an English input leaves tr None and no file is written.
        if args.translation_output and tr is not None:
            os.makedirs(os.path.dirname(os.path.abspath(args.translation_output)),
                        exist_ok=True)
            with open(args.translation_output, "w", encoding="utf-8") as f:
                f.write(tr + "\n")
        print(f"[REFINER] mode      : {'revise (verify-loop)' if revise else 'normal'}")
        print(f"[REFINER] raw       : {args.prompt}")
        if revise:
            print(f"[REFINER] prev      : {args.prev_prompt}")
            print(f"[REFINER] feedback  : {args.feedback}")
        if tr is not None:
            print(f"[REFINER] translated: {tr}")
            if args.translation_output:
                print(f"[REFINER] wrote tr  : {args.translation_output}")
        if is_fb:
            _fb_src = "PREV prompt" if revise else "RAW prompt"
            print(f"[REFINER] WARN fallback -> using {_fb_src}. reason={reason} "
                  f"candidate={cand!r}")
        else:
            print(f"[REFINER] refined   : {final}")
        print(f"[REFINER] wrote     : {args.output}")
    else:
        with open(args.batch_in, encoding="utf-8") as f:
            prompts = [ln.strip() for ln in f if ln.strip() and not ln.lstrip().startswith("#")]
        n_fb = 0
        with open(args.batch_out, "w", encoding="utf-8") as fout:
            for i, p in enumerate(prompts, 1):
                final, is_fb, reason, cand, tr = refine_one(
                    tok, model, sys_enrich, sys_translate, p, args.max_new_tokens
                )
                n_fb += int(is_fb)
                fout.write(json.dumps(
                    {"raw": p, "refined": final, "translation": tr,
                     "fallback": is_fb, "reason": reason, "candidate": cand},
                    ensure_ascii=False) + "\n")
                tag = "FALLBACK" if is_fb else "ok"
                extra = f"  (tr: {tr})" if tr is not None else ""
                print(f"[REFINER] {i:2d}/{len(prompts)} {tag:8s} | {p}{extra}  ->  {final}")
        print(f"[REFINER] batch done: {len(prompts)} prompts, {n_fb} fallback(s) "
              f"-> {args.batch_out}")

    if device == "cuda":
        res = torch.cuda.max_memory_reserved() / 1024 ** 2
        alloc = torch.cuda.max_memory_allocated() / 1024 ** 2
    else:
        res = alloc = 0.0
    print(f"[VRAM] peak_reserved_mb={res:.1f}")
    print(f"[VRAM] peak_allocated_mb={alloc:.1f}")
    print(f"[TIME] stage_seconds={time.time() - t0:.1f}")


if __name__ == "__main__":
    main()

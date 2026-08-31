"""Isolated litmus test: NLLB-200-distilled-600M as a translation-only drop-in
for the fa->en stage (1a) of the Prompt Refiner (Patch #3 / planned Patch #11).

This is a STANDALONE comparison script. It is NOT wired into
scripts/run_baseline.py or pipeline/prompt_refiner/ and it changes nothing on
the default pipeline path -- it only prints numbers so the adopt/reject call
can be made by hand against the pre-committed threshold (NLLB adopted only if
its score is strictly greater than 5/12).

What it does
------------
For the 12 Persian test prompts of the Week-3 repetition_penalty ablation
(scripts/eval/refiner_prompts_fa.txt -- the same set, not a new one):

  1. NLLB translation-only, fa->en, greedy:
     src_lang = pes_Arab, forced BOS = eng_Latn, num_beams=1, do_sample=False.
     Model: facebook/nllb-200-distilled-600M, loaded from the local path
     third_party/nllb-200-distilled-600M/ (manual browser download -- see
     MODELS.md; env var NLLB_MODEL_ID overrides).

  2. The CURRENT Qwen3-1.7B two-stage translation output for the same 12
     prompts, read verbatim from the documented Week-3 iteration-3 run
     results/eval/refiner_week3/20260828-232443/refined.jsonl (its "translation"
     field). That run is the one CLAUDE.md records as "5 correct (میز,
     تخت‌خواب, آچار فرانسه, اسب, گلدان تزئینی), 0 near-miss, 7 wrong" -- i.e.
     Qwen3 scores 5/12 under the rubric below. Override with --qwen-jsonl.

  3. The identical Week-3 pass/fail rubric (object-identity correctness -- the
     same "correct" vs "near-miss / wrong" call, including the documented idiom
     / terminology cases "آچار فرانسه" -> adjustable wrench and "شمعدان" ->
     candle holder, not candle) is applied to BOTH columns. RUBRIC below is
     keyword-based and is verified to reproduce Qwen3 = 5/12 on run
     20260828-232443.

Output: a side-by-side table
    #  | prompt | Qwen3 output | P/F | NLLB output | P/F
plus final counts "Qwen3 X/12", "NLLB Y/12", and a copy of the raw table +
per-row JSON under results/experiments/nllb_litmus/<timestamp>/.

    envs/nllb/bin/python experiments/nllb_litmus.py
    envs/nllb/bin/python experiments/nllb_litmus.py --device cpu

VRAM: NLLB-200-distilled-600M is ~600M params; loaded here in fp32 that is
~2.4GB of weights + a small activation/beam footprint -> well under the GTX
1660Ti's 6144 MiB (isolated stage, nothing else resident). No warning needed.
"""

import argparse
import datetime as _dt
import json
import os
import sys
import time

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

MODEL_ID = os.environ.get(
    "NLLB_MODEL_ID",
    os.path.join(PROJECT_ROOT, "third_party", "nllb-200-distilled-600M"),
)
FA_PROMPTS = os.path.join(PROJECT_ROOT, "scripts", "eval", "refiner_prompts_fa.txt")
QWEN_JSONL_DEFAULT = os.path.join(
    PROJECT_ROOT, "results", "eval", "refiner_week3", "20260828-232443", "refined.jsonl"
)
OUT_ROOT = os.path.join(PROJECT_ROOT, "results", "experiments", "nllb_litmus")

SRC_LANG = "pes_Arab"
TGT_LANG = "eng_Latn"
MAX_NEW_TOKENS = 64

# --- Week-3 pass/fail rubric ------------------------------------------------
# One entry per prompt, in the fixed order of refiner_prompts_fa.txt.
# `groups`: a list of OR-groups; the translation PASSES iff every group has at
# least one of its substrings present (case-insensitive). This encodes
# object-identity correctness -- the same criterion the Week-3 notes used to
# separate "correct" from "near-miss / wrong", including the two documented
# idiom / terminology cases (adjustable wrench, candle-holder-not-candle).
# Verified: applied to run 20260828-232443's Qwen3 "translation" field this
# yields exactly 5/12 (میز, تخت‌خواب, آچار فرانسه, اسب, گلدان تزئینی) -- the
# figure CLAUDE.md records for that run.
RUBRIC = [
    {"fa": "یک میز چوبی",                 "expect": "wooden table",
     "groups": [["table"]]},
    {"fa": "مبل تک‌نفره",                  "expect": "single-seat sofa / armchair",
     "groups": [["sofa", "couch", "armchair", "loveseat", "settee"]]},
    {"fa": "یک تخت‌خواب یک‌نفره",          "expect": "single bed",
     "groups": [["bed"]]},
    {"fa": "یک بشقاب",                     "expect": "a plate",
     "groups": [["plate"]]},
    {"fa": "کاسه سفالی",                   "expect": "clay / earthenware bowl",
     "groups": [["bowl"]]},
    {"fa": "یک قوری چای آبی‌رنگ",          "expect": "blue teapot",
     "groups": [["teapot", "tea pot"]]},
    {"fa": "آچار فرانسه",                  "expect": "an adjustable wrench (idiom)",
     "groups": [["wrench", "spanner"]]},
    {"fa": "یک پیچ‌گوشتی دوسو",            "expect": "flathead / slotted screwdriver",
     "groups": [["screwdriver"]]},
    {"fa": "یک متر نواری فلزی",            "expect": "metal tape measure",
     "groups": [["tape measure", "measuring tape", "tape-measure"]]},
    {"fa": "یک شمعدان برنجی",             "expect": "brass candle holder (not a candle)",
     "groups": [["candle holder", "candleholder", "candle-holder",
                 "candlestick", "candelabra"]]},
    {"fa": "مجسمه‌ی یک اسب",              "expect": "horse statue",
     "groups": [["horse"], ["statue", "sculpture", "figurine", "figure"]]},
    {"fa": "یک گلدان تزئینی با طرح گل",    "expect": "decorative vase w/ floral pattern",
     "groups": [["vase"]]},
]


def score(translation):
    """True iff `translation` names the correct object under the Week-3 rubric."""
    idx = score._idx
    t = (translation or "").lower()
    groups = RUBRIC[idx]["groups"]
    return all(any(sub in t for sub in group) for group in groups)


def scored_rows(translations):
    """translations: list[str] aligned to RUBRIC order -> list of (pass:bool)."""
    out = []
    for i, tr in enumerate(translations):
        score._idx = i
        out.append(score(tr))
    return out


# --- inputs ---------------------------------------------------------------
def load_fa_prompts():
    prompts = [
        ln.strip()
        for ln in open(FA_PROMPTS, encoding="utf-8")
        if ln.strip() and not ln.lstrip().startswith("#")
    ]
    if len(prompts) != len(RUBRIC):
        raise SystemExit(
            f"expected {len(RUBRIC)} prompts in {FA_PROMPTS}, got {len(prompts)}"
        )
    for p, r in zip(prompts, RUBRIC):
        if p != r["fa"]:
            print(f"[WARN] prompt/rubric mismatch by text:\n"
                  f"       file  : {p!r}\n       rubric: {r['fa']!r}\n"
                  f"       (continuing positionally -- order is authoritative)")
    return prompts


def load_qwen_translations(jsonl_path, fa_prompts):
    """Read the 'translation' field from the documented Qwen3 two-stage run,
    aligned to fa_prompts order."""
    if not os.path.isfile(jsonl_path):
        raise SystemExit(
            f"[QWEN] jsonl not found: {jsonl_path}\n"
            f"       This is the documented Week-3 iteration-3 run "
            f"(results/eval/refiner_week3/20260828-232443/refined.jsonl).\n"
            f"       Pass --qwen-jsonl to point elsewhere."
        )
    recs = [json.loads(ln) for ln in open(jsonl_path, encoding="utf-8") if ln.strip()]
    by_raw = {r.get("raw", "").strip(): r for r in recs}
    trans = []
    for i, fa in enumerate(fa_prompts):
        rec = by_raw.get(fa.strip())
        if rec is None and i < len(recs):
            rec = recs[i]  # positional fallback (same set, same order)
        if rec is None:
            raise SystemExit(f"[QWEN] no record for prompt {i + 1}: {fa!r}")
        tr = rec.get("translation")
        if tr is None:
            raise SystemExit(
                f"[QWEN] record for {fa!r} has no 'translation' field -- this "
                f"jsonl predates the two-stage split; use run 20260828-232443."
            )
        trans.append(tr.strip())
    return trans


# --- NLLB ---------------------------------------------------------------
def nllb_translate_all(fa_prompts, device):
    if not os.path.isdir(MODEL_ID):
        raise SystemExit(
            f"[NLLB] model dir not found: {MODEL_ID}\n"
            f"       Download facebook/nllb-200-distilled-600M manually from the\n"
            f"       browser and place it there -- see MODELS.md. Or set "
            f"NLLB_MODEL_ID.\n"
            f"       (~2.5GB -> manual browser route, same as the Qwen3 / LLaVA "
            f"weights.)"
        )
    print(f"[NLLB] model : {MODEL_ID}")
    print(f"[NLLB] device: {device}   dtype: float32   (~2.4GB weights, isolated)")
    print(f"[NLLB] {SRC_LANG} -> {TGT_LANG}, greedy (num_beams=1, do_sample=False)")

    t0 = time.time()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    tok = AutoTokenizer.from_pretrained(MODEL_ID, src_lang=SRC_LANG)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32)
    model.to(device)
    model.eval()
    print(f"[NLLB] loaded in {time.time() - t0:.1f}s")

    # target language id -- API has moved around between transformers versions
    forced_bos = tok.convert_tokens_to_ids(TGT_LANG)
    if forced_bos is None or forced_bos == tok.unk_token_id:
        lut = getattr(tok, "lang_code_to_id", None)
        if lut and TGT_LANG in lut:
            forced_bos = lut[TGT_LANG]
        else:
            raise SystemExit(f"[NLLB] could not resolve target lang id for {TGT_LANG}")

    outs = []
    for i, fa in enumerate(fa_prompts, 1):
        enc = tok(fa, return_tensors="pt").to(device)
        with torch.no_grad():
            gen = model.generate(
                **enc,
                forced_bos_token_id=forced_bos,
                num_beams=1,
                do_sample=False,
                max_new_tokens=MAX_NEW_TOKENS,
            )
        txt = tok.batch_decode(gen, skip_special_tokens=True)[0].strip()
        outs.append(txt)
        print(f"[NLLB] {i:2d}/12  {fa}  ->  {txt}")

    if device == "cuda":
        res = torch.cuda.max_memory_reserved() / 1024 ** 2
        alloc = torch.cuda.max_memory_allocated() / 1024 ** 2
        print(f"[NLLB] VRAM peak reserved={res:.1f} MiB  allocated={alloc:.1f} MiB")
    return outs


# --- table ---------------------------------------------------------------
def _clip(s, n):
    s = s.replace("\n", " ")
    return s if len(s) <= n else s[: n - 1] + "…"


def render_table(fa_prompts, qwen, qwen_pf, nllb, nllb_pf):
    QW, NW, PW = 42, 42, 24
    lines = []
    head = (f"{'#':>2}  {'prompt (fa)':<{PW}}  {'Qwen3 (1a) output':<{QW}}  P/F  "
            f"{'NLLB-600M output':<{NW}}  P/F")
    lines.append(head)
    lines.append("-" * len(head))
    for i in range(len(fa_prompts)):
        lines.append(
            f"{i + 1:>2}  "
            f"{_clip(fa_prompts[i], PW):<{PW}}  "
            f"{_clip(qwen[i], QW):<{QW}}  "
            f"{'PASS' if qwen_pf[i] else 'FAIL':<4} "
            f"{_clip(nllb[i], NW):<{NW}}  "
            f"{'PASS' if nllb_pf[i] else 'FAIL'}"
        )
    lines.append("-" * len(head))
    lines.append(f"    Qwen3: {sum(qwen_pf)}/12        NLLB: {sum(nllb_pf)}/12")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--qwen-jsonl", default=QWEN_JSONL_DEFAULT,
                    help="refined.jsonl whose 'translation' field is the Qwen3 "
                         "two-stage fa->en output (default: the documented "
                         "Week-3 iteration-3 run 20260828-232443).")
    args = ap.parse_args()

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("[WARN] --device cuda but torch.cuda.is_available() is False -> cpu")
        device = "cpu"

    fa_prompts = load_fa_prompts()
    qwen = load_qwen_translations(args.qwen_jsonl, fa_prompts)
    print(f"[QWEN] source: {args.qwen_jsonl}")
    for i, tr in enumerate(qwen, 1):
        print(f"[QWEN] {i:2d}/12  {fa_prompts[i - 1]}  ->  {tr}")
    print()

    nllb = nllb_translate_all(fa_prompts, device)
    print()

    qwen_pf = scored_rows(qwen)
    nllb_pf = scored_rows(nllb)

    table = render_table(fa_prompts, qwen, qwen_pf, nllb, nllb_pf)
    print(table)
    print()
    print(f"FINAL COUNTS:  Qwen3 {sum(qwen_pf)}/12   NLLB {sum(nllb_pf)}/12")
    print("(Decision rule, applied by hand, not here: adopt NLLB only if its "
          "count is strictly greater than 5/12.)")

    ts = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = os.path.join(OUT_ROOT, ts)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "table.txt"), "w", encoding="utf-8") as f:
        f.write(table + "\n")
    rows = [
        {
            "n": i + 1,
            "prompt_fa": fa_prompts[i],
            "expected": RUBRIC[i]["expect"],
            "rubric_groups": RUBRIC[i]["groups"],
            "qwen3_translation": qwen[i],
            "qwen3_pass": qwen_pf[i],
            "nllb_translation": nllb[i],
            "nllb_pass": nllb_pf[i],
        }
        for i in range(len(fa_prompts))
    ]
    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "qwen_jsonl": args.qwen_jsonl,
                "nllb_model": MODEL_ID,
                "device": device,
                "src_lang": SRC_LANG,
                "tgt_lang": TGT_LANG,
                "decoding": "greedy (num_beams=1, do_sample=False)",
                "qwen3_count": sum(qwen_pf),
                "nllb_count": sum(nllb_pf),
                "rows": rows,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"\nwrote {out_dir}/table.txt  and  results.json")


if __name__ == "__main__":
    main()

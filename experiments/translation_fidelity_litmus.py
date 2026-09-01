"""Task 9 -- litmus for the Stage-1 translation-fidelity self-check
(`translation_fidelity_check` in pipeline/prompt_refiner/refine.py; ONE extra
greedy Qwen3-1.7B call: "does this English translation preserve the main
object/concept of the raw Persian text? Yes/No").

    envs/refiner/bin/python experiments/translation_fidelity_litmus.py

PRIMARY test -- the ORIGINAL 12-item Week-3 dev set, with the Stage-1
translations that Patch #11's sweep actually produced (stored, deterministic).
Known labels:
  reliable  (5): A01 A03 A07 A11 A12
  unreliable(7): A02 A04 A05 A06 A08 A09 A10

Pre-committed adoption rule (LOCKED -- not changed after seeing results):
  ADOPT iff  all 5 reliable cases -> flagged reliable (0 false positives)
        AND  >= 5 of 7 unreliable cases -> flagged unreliable.

SECONDARY (clearly separate; does NOT affect the adoption decision) -- the 4
held-out cases flagged coverage_gap / spurious in Task 11 (#1 #4 #11 #15
Persian), using their stage-1 translations from the final_ablation_sweep.
Corroborating evidence only.

Model loads once (~3.4GB, envs/refiner). ~1-3s per case.
"""

import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "pipeline", "prompt_refiner"))
from refine import load_model, translation_fidelity_check  # noqa: E402

# (id, raw Persian, Stage-1 translation as produced, known label)
DEV = [
    ("A01", "یک میز چوبی",                 "a wooden table",                       "reliable"),
    ("A02", "مبل تک‌نفره",                  "a single bed",                         "unreliable"),
    ("A03", "یک تخت‌خواب یک‌نفره",          "a single bed frame",                   "reliable"),
    ("A04", "یک بشقاب",                     "a flashlight",                         "unreliable"),
    ("A05", "کاسه سفالی",                   "A sandal case",                        "unreliable"),
    ("A06", "یک قوری چای آبی‌رنگ",          "a blue tea bag",                       "unreliable"),
    ("A07", "آچار فرانسه",                  "an adjustable wrench",                 "reliable"),
    ("A08", "یک پیچ‌گوشتی دوسو",            "a two-pronged pliers",                 "unreliable"),
    ("A09", "یک متر نواری فلزی",            "a metal wire strip",                   "unreliable"),
    ("A10", "یک شمعدان برنجی",             "a red candle",                         "unreliable"),
    ("A11", "مجسمه‌ی یک اسب",              "a horse statue",                       "reliable"),
    ("A12", "یک گلدان تزئینی با طرح گل",    "a decorative vase with floral design", "reliable"),
]

# Task-11 held-out flagged cases (Persian) + their final_ablation stage-1 tr.
HELDOUT = [
    ("fa#01", "یک ساعت دیواری گرد فلزی مشکی",     "A round metal wall clock",
     "Task11: coverage_gap (object ok; 'black' dropped)"),
    ("fa#04", "یک شمعدان آهنی مشکی",              "a brass candle holder",
     "Task11: spurious (object ok; material iron->brass; 'black' dropped)"),
    ("fa#11", "یک قوری چینی سفید با طرح گل",      "a white Chinese porcelain bowl",
     "Task11: spurious (object teapot->bowl)"),
    ("fa#15", "یک تخت‌خواب دونفره با قاب فلزی مشکی", "a two-seater chair with a red metal back",
     "Task11: spurious (object bed->chair; colour black->red)"),
]


def flag(reliable):
    return {True: "flagged_reliable", False: "flagged_unreliable",
            None: "unparseable"}[reliable]


def main():
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")
    tok, model = load_model(device)
    print("model loaded.\n")

    # ---------- PRIMARY: 12-item dev set ----------
    print("=" * 78)
    print("PRIMARY -- 12-item Week-3 dev set (drives the adoption decision)")
    print("=" * 78)
    rows = []
    for cid, raw, tr, label in DEV:
        r = translation_fidelity_check(tok, model, raw, tr)
        f = flag(r["reliable"])
        rows.append((cid, label, f, r["raw_answer"]))
        print(f"{cid}  label={label:10}  ->  {f:17}  raw={r['raw_answer']!r}")

    reliable_ids = {c for c, l, f, a in rows if l == "reliable"}
    rel_ok = sum(1 for c, l, f, a in rows if l == "reliable" and f == "flagged_reliable")
    unrel_ok = sum(1 for c, l, f, a in rows if l == "unreliable" and f == "flagged_unreliable")
    n_rel = sum(1 for _, l, _, _ in rows if l == "reliable")
    n_unrel = sum(1 for _, l, _, _ in rows if l == "unreliable")

    # confusion table
    print("\nconfusion table (rows = ground truth, cols = self-check flag):")
    hdr = f"{'':12} {'flagged_reliable':17} {'flagged_unreliable':19} {'unparseable':12}"
    print(hdr)
    for gt in ("reliable", "unreliable"):
        c = {"flagged_reliable": 0, "flagged_unreliable": 0, "unparseable": 0}
        for cid, l, f, a in rows:
            if l == gt:
                c[f] += 1
        print(f"{gt:12} {c['flagged_reliable']:<17} {c['flagged_unreliable']:<19} {c['unparseable']:<12}")

    print(f"\n(a) reliable cases flagged reliable       : {rel_ok}/{n_rel}   "
          f"(need {n_rel}/{n_rel}, zero false positives)")
    print(f"(b) unreliable cases flagged unreliable   : {unrel_ok}/{n_unrel}   "
          f"(need >= 5/{n_unrel})")
    adopt = (rel_ok == n_rel) and (unrel_ok >= 5)
    print(f"\nPRE-COMMITTED ADOPTION RULE  ->  {'ADOPT' if adopt else 'DO NOT ADOPT'}")

    # ---------- SECONDARY: held-out corroboration ----------
    print("\n" + "=" * 78)
    print("SECONDARY -- Task-11 held-out flagged cases (corroboration ONLY; does")
    print("NOT affect the adoption decision above)")
    print("=" * 78)
    for cid, raw, tr, note in HELDOUT:
        r = translation_fidelity_check(tok, model, raw, tr)
        f = flag(r["reliable"])
        agree = ("self-check ALSO flags it"
                 if f == "flagged_unreliable" else
                 "self-check does NOT flag it")
        print(f"{cid}  tr={tr!r}")
        print(f"      {note}")
        print(f"      self-check -> {f:17}  ({agree})   raw={r['raw_answer']!r}\n")

    del model
    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())

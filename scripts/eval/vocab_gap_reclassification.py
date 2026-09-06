"""TASK 27B -- post-hoc reclassification of the 7 Persian cond-4
identity_status=="unknown" rejections.

READ-ONLY. No re-runs, no scoring, no code/KNOWN_OBJECTS change. Emits a
correction record only.

The 7 items (fa 6, 9, 10, 14, 16, 17, 20) were all logged as
`correctly_rejected` in Week 6. This script splits them by whether the
stage-1 fa->en translation named a DIFFERENT object (MISTRANSLATION -> the
reject was correct) or a semantically-correct object whose noun is simply
absent from the 16-family KNOWN_OBJECTS list (VOCABULARY_GAP -> FALSE
REJECT), per the rule fixed before inspection:

  "Would a competent bilingual reader, given only the Persian prompt, accept
   the translated noun as naming the same object? yes -> VOCABULARY_GAP."

AMBIGUOUS is kept as its own bucket and not forced.

Sources (read only):
  scripts/eval/final_ablation_sweep.py            -> EN_PROMPTS / FA_PROMPTS
  results/eval/final_ablation_sweep/20260831-095548/summary.json
      -> cond4_classification.{breakdown_FA, breakdown_EN, per_item}

  envs/eval_metrics/bin/python scripts/eval/vocab_gap_reclassification.py
"""

import csv
import datetime as _dt
import json
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "eval"))
import final_ablation_sweep as S  # noqa: E402

SUMMARY = os.path.join(ROOT, "results", "eval", "final_ablation_sweep",
                       "20260831-095548", "summary.json")
OUT_ROOT = os.path.join(ROOT, "results", "eval", "vocab_gap_reclassification")

ITEMS = [6, 9, 10, 14, 16, 17, 20]

# Fixed judgement per item (rule applied BEFORE detailed inspection; see docstring).
# maps_to = the KNOWN_OBJECTS family the noun should have resolved to (VOCAB_GAP only).
JUDGEMENT = {
    6: dict(
        head_noun="flowerpot",
        cls="VOCABULARY_GAP",
        maps_to="vase",
        reason="Persian noun گلدان denotes a vase/flowerpot vessel; 'flowerpot' is an "
               "accepted bilingual rendering of گلدان; it fails only because 'flowerpot' "
               "is not in the 16-family KNOWN_OBJECTS list.",
    ),
    9: dict(
        head_noun="ribbon strip",
        cls="MISTRANSLATION",
        maps_to="",
        reason="متر نواری = tape measure (a measuring tool); 'ribbon strip' drops the "
               "measuring sense entirely and names a strip of ribbon -> different object.",
    ),
    10: dict(
        head_noun="bell timer",
        cls="AMBIGUOUS",
        maps_to="",
        reason="ساعت = clock (a KNOWN_OBJECTS family), but the translated head noun is "
               "'timer', a related-but-distinct instrument; 'bell timer' is a loose "
               "description of an alarm clock -- not cleanly the same object nor cleanly "
               "a different one.",
    ),
    14: dict(
        head_noun="couch",
        cls="VOCABULARY_GAP",
        maps_to="sofa",
        reason="مبل = sofa/couch; 'couch' is an exact synonym of 'sofa'; it fails only "
               "because 'couch' is not in the 16-family KNOWN_OBJECTS list.",
    ),
    16: dict(
        head_noun="tile",
        cls="MISTRANSLATION",
        maps_to="",
        reason="بشقاب = plate (tableware you eat from); 'tile' is a flat surfacing piece "
               "for walls/floors -> different object.",
    ),
    17: dict(
        head_noun="salad box",
        cls="MISTRANSLATION",
        maps_to="",
        reason="کاسه = bowl (open round vessel); 'box' is a closed rectangular container "
               "-> different object (the documented کاسه -> case/box error family).",
    ),
    20: dict(
        head_noun="walking stick",
        cls="MISTRANSLATION",
        maps_to="",
        reason="ماگ = mug (a direct loanword); 'walking stick' is unrelated -- راه‌راه "
               "('striped') was misparsed toward 'walking' -- so the translation names a "
               "different object.",
    ),
}

ORIG_FA = {"genuine_accept": 6, "coverage_gap_accept": 1, "spurious_accept": 3,
           "correctly_rejected": 7, "rejected_on_real_signal": 3}


def _commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"],
                                       cwd=ROOT, text=True).strip()
    except Exception:
        return None


def main():
    d = json.load(open(SUMMARY))
    cc = d["cond4_classification"]
    pi = {(r["lang"], r["item"]): r for r in cc["per_item"]}

    # sanity: the 7 items are exactly the FA correctly_rejected / unknown set
    fa_unknown = sorted(r["item"] for r in cc["per_item"]
                        if r["lang"] == "fa" and r["identity_status"] == "unknown")
    assert fa_unknown == sorted(ITEMS), (fa_unknown, ITEMS)

    rows = []
    for it in ITEMS:
        j = JUDGEMENT[it]
        p = pi[("fa", it)]
        rows.append({
            "item": it,
            "persian_prompt": S.FA_PROMPTS[it - 1],
            "stage1_translation": p["proxy"],
            "true_en_prompts_equivalent": S.EN_PROMPTS[it - 1],
            "failed_head_noun": j["head_noun"],
            "week6_classification": p["classification"],
            "reclassification": j["cls"],
            "vocab_gap_maps_to_KNOWN_OBJECTS_family": j["maps_to"],
            "reasoning": j["reason"],
        })

    counts = {"MISTRANSLATION": 0, "VOCABULARY_GAP": 0, "AMBIGUOUS": 0}
    for r in rows:
        counts[r["reclassification"]] += 1

    # corrected FA cond-4 decomposition
    n_mis = counts["MISTRANSLATION"]
    n_gap = counts["VOCABULARY_GAP"]
    n_amb = counts["AMBIGUOUS"]
    corrected_fa = {
        "genuine_accept": ORIG_FA["genuine_accept"],
        "coverage_gap_accept": ORIG_FA["coverage_gap_accept"],
        "spurious_accept": ORIG_FA["spurious_accept"],
        "correctly_rejected": n_mis,                       # was 7
        "false_reject_vocab_gap": n_gap,                   # NEW, was implicit 0
        "ambiguous_vocab": n_amb,                          # NEW, was implicit 0
        "rejected_on_real_signal": ORIG_FA["rejected_on_real_signal"],
    }
    assert sum(corrected_fa.values()) == 20
    assert sum(ORIG_FA.values()) == 20

    # rejected_on_real_signal unaffected?
    ros = sorted((r["lang"], r["item"]) for r in cc["per_item"]
                 if r["classification"] == "rejected_on_real_signal")
    ros_en = [x for x in ros if x[0] == "en"]
    ros_fa = [x for x in ros if x[0] == "fa"]
    overlap = [x for x in ros if x[0] == "fa" and x[1] in ITEMS]

    ts = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = os.path.join(OUT_ROOT, ts)
    os.makedirs(out_dir, exist_ok=True)

    with open(os.path.join(out_dir, "reclassification.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)

    meta = {
        "task": "TASK 27B -- post-hoc vocab-gap reclassification of 7 FA cond-4 'unknown' rejections",
        "generated": _dt.datetime.now().isoformat(timespec="seconds"),
        "commit": _commit(),
        "nature": "POST-HOC CORRECTION based on information extracted in Task 27 "
                  "(the 7 stage-1 translations). NOT a change to any pre-committed "
                  "criterion and NOT a code / KNOWN_OBJECTS change. Week-6 numbers "
                  "stand as recorded; this is an additional decomposition.",
        "rule_fixed_before_inspection": (
            "Would a competent bilingual reader, given only the Persian prompt, accept "
            "the translated noun as naming the same object? yes -> VOCABULARY_GAP "
            "(false reject); the translation names a different object -> MISTRANSLATION "
            "(reject was correct); cannot cleanly decide -> AMBIGUOUS."),
        "source": SUMMARY,
        "counts": counts,
        "original_FA_cond4": ORIG_FA,
        "corrected_FA_cond4": corrected_fa,
        "vocab_gap_family_map": {r["failed_head_noun"]: r["vocab_gap_maps_to_KNOWN_OBJECTS_family"]
                                 for r in rows if r["reclassification"] == "VOCABULARY_GAP"},
        "rejected_on_real_signal": {
            "EN": [f"{l}{i}" for l, i in ros_en], "FA": [f"{l}{i}" for l, i in ros_fa],
            "EN_count": len(ros_en), "FA_count": len(ros_fa),
            "overlap_with_the_7_reclassified_items": overlap,
            "affected_by_this_reclassification": bool(overlap),
        },
    }
    json.dump(meta, open(os.path.join(out_dir, "meta.json"), "w"),
              ensure_ascii=False, indent=2)

    _md(out_dir, rows, counts, corrected_fa, meta)
    print(f"[vocab_gap_reclassification] wrote {out_dir}/")
    _console(rows, counts, corrected_fa, meta)


def _md(out_dir, rows, counts, corrected_fa, meta):
    L = ["# TASK 27B -- vocab-gap reclassification of the 7 FA cond-4 'unknown' rejections",
         "",
         f"commit `{meta['commit']}` · source `{os.path.relpath(meta['source'], ROOT)}`",
         "",
         "**This is a POST-HOC correction** based on the 7 stage-1 translations "
         "extracted in Task 27. It is **not** a change to any pre-committed criterion "
         "and **not** a code / KNOWN_OBJECTS change. The Week-6 figures stand as "
         "recorded; the table below adds a decomposition of the 7 `correctly_rejected` "
         "FA items.", "",
         "Rule (fixed before inspecting the items): *would a competent bilingual reader, "
         "given only the Persian prompt, accept the translated noun as naming the same "
         "object? yes -> VOCABULARY_GAP (false reject); different object -> MISTRANSLATION "
         "(reject correct); cannot cleanly decide -> AMBIGUOUS.*", "",
         "## Per-item", "",
         "| item | Persian prompt | stage-1 translation | true EN_PROMPTS equivalent | "
         "failed head noun | class | reasoning |",
         "|--:|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| fa{r['item']} | {r['persian_prompt']} | {r['stage1_translation']} | "
                 f"{r['true_en_prompts_equivalent']} | {r['failed_head_noun']} | "
                 f"**{r['reclassification']}** | {r['reasoning']} |")
    L += ["", "## Counts", "",
          f"- MISTRANSLATION: **{counts['MISTRANSLATION']}**  (fa 9, 16, 17, 20)",
          f"- VOCABULARY_GAP: **{counts['VOCABULARY_GAP']}**  (fa 6, 14)",
          f"- AMBIGUOUS: **{counts['AMBIGUOUS']}**  (fa 10)", "",
          "## VOCABULARY_GAP noun -> KNOWN_OBJECTS family it should have mapped to", ""]
    for n, fam in meta["vocab_gap_family_map"].items():
        L.append(f"- `{n}` -> **{fam}**")
    L += ["", "## FA cond-4 decomposition -- Week-6 original vs corrected", "",
          "| class | Week-6 original | corrected |", "|---|--:|--:|"]
    order = ["genuine_accept", "coverage_gap_accept", "spurious_accept",
             "correctly_rejected", "false_reject_vocab_gap", "ambiguous_vocab",
             "rejected_on_real_signal"]
    orig = dict(meta["original_FA_cond4"])
    for k in order:
        o = orig.get(k, 0)
        c = corrected_fa.get(k, 0)
        tag = "  *(new)*" if k in ("false_reject_vocab_gap", "ambiguous_vocab") else ""
        L.append(f"| {k}{tag} | {o} | {c} |")
    L.append(f"| **total** | {sum(orig.values())} | {sum(corrected_fa.values())} |")
    L += ["", "FA raw accept rate 10/20 and FA reject 10/20 are unchanged; only the "
          "10 rejects are re-split: correctly_rejected 7 -> 4, plus 2 "
          "false_reject_vocab_gap and 1 ambiguous_vocab (rejected_on_real_signal "
          "stays 3).", "",
          "## rejected_on_real_signal -- unaffected?", "",
          f"- EN: {meta['rejected_on_real_signal']['EN']}  (count {meta['rejected_on_real_signal']['EN_count']})",
          f"- FA: {meta['rejected_on_real_signal']['FA']}  (count {meta['rejected_on_real_signal']['FA_count']})",
          f"- overlap with the 7 reclassified items: "
          f"{meta['rejected_on_real_signal']['overlap_with_the_7_reclassified_items'] or 'none'}",
          f"- **EN 4/20 vs FA 3/20 rejected_on_real_signal is "
          f"{'AFFECTED' if meta['rejected_on_real_signal']['affected_by_this_reclassification'] else 'UNAFFECTED'}** "
          f"by this reclassification."]
    open(os.path.join(out_dir, "report.md"), "w").write("\n".join(L))


def _console(rows, counts, corrected_fa, meta):
    print("\n=== per-item ===")
    for r in rows:
        print(f"fa{r['item']:>2}  {r['reclassification']:14}  head='{r['failed_head_noun']}'  "
              f"tr='{r['stage1_translation']}'")
        print(f"      {r['reasoning']}")
    print("\ncounts:", counts)
    print("vocab_gap map:", meta["vocab_gap_family_map"])
    print("\n=== FA cond-4: original -> corrected ===")
    order = ["genuine_accept", "coverage_gap_accept", "spurious_accept",
             "correctly_rejected", "false_reject_vocab_gap", "ambiguous_vocab",
             "rejected_on_real_signal"]
    for k in order:
        print(f"  {k:26} {meta['original_FA_cond4'].get(k,0):>3} -> {corrected_fa.get(k,0):>3}")
    print(f"  {'total':26} {sum(meta['original_FA_cond4'].values()):>3} -> {sum(corrected_fa.values()):>3}")
    ros = meta["rejected_on_real_signal"]
    print(f"\nrejected_on_real_signal EN={ros['EN_count']} FA={ros['FA_count']}  "
          f"overlap={ros['overlap_with_the_7_reclassified_items'] or 'none'}  "
          f"affected={ros['affected_by_this_reclassification']}")


if __name__ == "__main__":
    main()

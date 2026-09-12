"""TASK 35 -- post-hoc reclassification of the 5 French cond-4
identity_status=="unknown" rejections, mirroring Task 27B's method exactly.

READ-ONLY. No re-runs, no scoring, no code/KNOWN_OBJECTS change.

The 5 items (fr 3, 4, 9, 11, 14) were logged as `correctly_rejected` in
results/eval/french_control_sweep/20260912-083940/classification.csv. This
script splits them by whether the stage-1 fr->en translation named a
DIFFERENT object (MISTRANSLATION -> the reject was correct) or a
semantically-correct synonym absent from the 16-family KNOWN_OBJECTS list
(VOCABULARY_GAP -> false reject), per the same rule Task 27B used:

  "Would a competent bilingual reader, given only the French prompt, accept
   the translated noun as naming the same object? yes -> VOCABULARY_GAP."

    envs/eval_metrics/bin/python scripts/eval/fr_vocab_gap_reclassification.py
"""

import csv
import datetime as _dt
import json
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CLASSIFICATION_CSV = os.path.join(ROOT, "results", "eval", "french_control_sweep",
                                  "20260912-083940", "classification.csv")
OUT_ROOT = os.path.join(ROOT, "results", "eval", "french_control_sweep",
                        "20260912-083940")

ITEMS = [3, 4, 9, 11, 14]

JUDGEMENT = {
    3: dict(
        head_noun="lamp",
        cls="MISTRANSLATION",
        maps_to="",
        reason="'bougeoir' denotes a candle holder (a vessel that holds a candle); "
               "'lamp' names an electric light fixture -- a different object with a "
               "different light source, not a bilingual-acceptable synonym.",
    ),
    4: dict(
        head_noun="oil lamp",
        cls="MISTRANSLATION",
        maps_to="",
        reason="Same as item 3 ('bougeoir' -> candle holder); 'oil lamp' compounds the "
               "error by naming a specific different lighting device.",
    ),
    9: dict(
        head_noun="measuring tape",
        cls="VOCABULARY_GAP",
        maps_to="tape measure",
        reason="'mètre ruban' = tape measure; 'measuring tape' is an exact, common "
               "English synonym (same object, reversed word order) -- it fails only "
               "because KNOWN_OBJECTS matches the literal phrase 'tape measure', not "
               "the synonym 'measuring tape'.",
    ),
    11: dict(
        head_noun="teacup",
        cls="MISTRANSLATION",
        maps_to="",
        reason="'théière' = teapot (a vessel with a spout for brewing/pouring tea); "
               "'teacup' names a cup for drinking tea -- a different, smaller object "
               "with no spout. Not a bilingual-acceptable synonym.",
    ),
    14: dict(
        head_noun="couch",
        cls="VOCABULARY_GAP",
        maps_to="sofa",
        reason="'canapé' = sofa/couch; 'couch' is an exact synonym of 'sofa' -- it "
               "fails only because 'couch' is not in the 16-family KNOWN_OBJECTS list. "
               "(Mirrors Task 27B's fa14 'مبل' -> 'couch' case exactly.)",
    ),
}


def _commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                       text=True).strip()
    except Exception:
        return None


def main():
    rows_by_item = {}
    with open(CLASSIFICATION_CSV, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows_by_item[int(row["item"])] = row

    fr_unknown = sorted(i for i, r in rows_by_item.items()
                        if r["identity_status"] == "unknown")
    assert fr_unknown == sorted(ITEMS), (fr_unknown, ITEMS)

    rows = []
    for it in ITEMS:
        j = JUDGEMENT[it]
        r = rows_by_item[it]
        rows.append({
            "item": it,
            "french_prompt": r["prompt_fr"],
            "stage1_translation": r["proxy"],
            "en_prompt_equivalent": r["prompt_en"],
            "failed_head_noun": j["head_noun"],
            "week6_style_classification": r["classification"],
            "reclassification": j["cls"],
            "vocab_gap_maps_to_KNOWN_OBJECTS_family": j["maps_to"],
            "reasoning": j["reason"],
        })

    counts = {"MISTRANSLATION": 0, "VOCABULARY_GAP": 0, "AMBIGUOUS": 0}
    for r in rows:
        counts[r["reclassification"]] += 1

    orig = {"genuine_accept": 5, "coverage_gap_accept": 5, "spurious_accept": 0,
           "correctly_rejected": 5, "rejected_on_real_signal": 5}
    corrected = {
        "genuine_accept": orig["genuine_accept"],
        "coverage_gap_accept": orig["coverage_gap_accept"],
        "spurious_accept": orig["spurious_accept"],
        "correctly_rejected": counts["MISTRANSLATION"],
        "false_reject_vocab_gap": counts["VOCABULARY_GAP"],
        "ambiguous_vocab": counts["AMBIGUOUS"],
        "rejected_on_real_signal": orig["rejected_on_real_signal"],
    }
    assert sum(orig.values()) == 20 and sum(corrected.values()) == 20

    with open(os.path.join(OUT_ROOT, "fr_vocab_gap_reclassification.csv"), "w",
              newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)

    meta = {
        "task": "TASK 35 -- vocab-gap reclassification of the 5 FR cond-4 'unknown' rejections",
        "generated": _dt.datetime.now().isoformat(timespec="seconds"),
        "commit": _commit(),
        "rule_fixed_before_inspection": (
            "Would a competent bilingual reader, given only the French prompt, accept "
            "the translated noun as naming the same object? yes -> VOCABULARY_GAP "
            "(false reject); different object -> MISTRANSLATION (reject correct); "
            "cannot cleanly decide -> AMBIGUOUS. Identical rule to Task 27B (Persian)."),
        "counts": counts,
        "original_FR_cond4": orig,
        "corrected_FR_cond4": corrected,
    }
    with open(os.path.join(OUT_ROOT, "fr_vocab_gap_reclassification_meta.json"), "w") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("=== per-item ===")
    for r in rows:
        print(f"fr{r['item']:>2}  {r['reclassification']:14}  head='{r['failed_head_noun']}'  "
              f"tr='{r['stage1_translation']}'")
    print("\ncounts:", counts)
    print("\ncorrected FR cond-4:", corrected)


if __name__ == "__main__":
    main()

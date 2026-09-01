"""Task 13 -- aggregate CLIP / ImageReward scores. READ-ONLY over
results/eval/metrics/<ts>/scores.csv. No scoring, no GPU. stdlib only.

    python3 scripts/eval/aggregate_metrics.py [results/eval/metrics/<ts>]

Produces <dir>/aggregates.json + <dir>/aggregates.csv and prints a plain-text
summary. Numbers only.
"""

import csv
import json
import os
import statistics as st
import sys

DEFAULT = os.path.join(os.path.dirname(__file__), "..", "..",
                       "results", "eval", "metrics", "20260901-105021")

COND_NAME = {1: "baseline", 2: "+refiner", 3: "+refiner+sparse",
             4: "+refiner+sparse+verify"}
CLASSES = ["genuine_accept", "coverage_gap_accept", "spurious_accept",
           "correctly_rejected", "rejected_on_real_signal"]


def ms(xs):
    xs = [float(x) for x in xs]
    return {
        "n": len(xs),
        "mean": round(st.mean(xs), 4) if xs else None,
        "std": round(st.pstdev(xs), 4) if len(xs) > 1 else (0.0 if xs else None),
    }


def main():
    d = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else DEFAULT)
    rows = list(csv.DictReader(open(os.path.join(d, "scores.csv"), encoding="utf-8")))
    for r in rows:
        r["condition"] = int(r["condition"])
        for k in ("clip_intent", "clip_selfconsistency",
                  "imagereward_intent", "imagereward_selfconsistency"):
            r[k] = float(r[k])

    out = {"source": os.path.join(d, "scores.csv"), "n_rows": len(rows)}

    # ---- 1. per-condition means, EN, cond 1-4 --------------------------
    # Task 14: also the self-consistency trend. cond 1 self == intent (no
    # refiner); cond 2-4 self == vs the enriched Stage-2 prompt (from
    # scores_corrected.csv after rescore_en_selfconsistency.py).
    part1 = {}
    for c in (1, 2, 3, 4):
        sub = [r for r in rows if r["group"] == "EN" and r["condition"] == c]
        part1[c] = {
            "condition_name": COND_NAME[c],
            "clip_intent": ms([r["clip_intent"] for r in sub]),
            "imagereward_intent": ms([r["imagereward_intent"] for r in sub]),
            "clip_selfconsistency": ms([r["clip_selfconsistency"] for r in sub]),
            "imagereward_selfconsistency":
                ms([r["imagereward_selfconsistency"] for r in sub]),
        }
    out["part1_EN_per_condition"] = part1

    # ---- 2. cond-4 (EN+FA) by identity_classification -----------------
    def by_class(group):
        sub = [r for r in rows if r["condition"] == 4
               and (group == "ALL" or r["group"] == group)]
        res = {}
        for cls in CLASSES + ["<other>"]:
            g = [r for r in sub if (r["identity_classification"] == cls
                                    or (cls == "<other>"
                                        and r["identity_classification"] not in CLASSES))]
            if not g and cls == "<other>":
                continue
            res[cls] = {
                "clip_intent": ms([r["clip_intent"] for r in g]),
                "imagereward_intent": ms([r["imagereward_intent"] for r in g]),
            }
        return res
    out["part2_cond4_by_identity_class"] = {
        "EN": by_class("EN"), "FA": by_class("FA"), "EN+FA": by_class("ALL"),
    }

    # ---- 3. cond-4 FA gap (selfconsistency - intent) by class ---------
    part3 = {}
    fa4 = [r for r in rows if r["group"] == "FA" and r["condition"] == 4]
    for cls in CLASSES + ["<other>"]:
        g = [r for r in fa4 if (r["identity_classification"] == cls
                                or (cls == "<other>"
                                    and r["identity_classification"] not in CLASSES))]
        if not g:
            continue
        part3[cls] = {
            "clip_gap_self_minus_intent":
                ms([r["clip_selfconsistency"] - r["clip_intent"] for r in g]),
            "imagereward_gap_self_minus_intent":
                ms([r["imagereward_selfconsistency"] - r["imagereward_intent"] for r in g]),
        }
    out["part3_cond4_FA_gap_by_identity_class"] = part3

    # ---- write json + flat csv -------------------------------------
    json.dump(out, open(os.path.join(d, "aggregates.json"), "w"),
              ensure_ascii=False, indent=2)

    flat = []
    for c, v in part1.items():
        for metric in ("clip_intent", "imagereward_intent",
                       "clip_selfconsistency", "imagereward_selfconsistency"):
            m = v[metric]
            flat.append(dict(table="1_EN_per_condition", key=f"cond{c}_{v['condition_name']}",
                             metric=metric, n=m["n"], mean=m["mean"], std=m["std"]))
    for grp, cd in out["part2_cond4_by_identity_class"].items():
        for cls, v in cd.items():
            for metric in ("clip_intent", "imagereward_intent"):
                m = v[metric]
                flat.append(dict(table="2_cond4_by_class", key=f"{grp}:{cls}",
                                 metric=metric, n=m["n"], mean=m["mean"], std=m["std"]))
    for cls, v in part3.items():
        for metric in ("clip_gap_self_minus_intent", "imagereward_gap_self_minus_intent"):
            m = v[metric]
            flat.append(dict(table="3_cond4_FA_gap_by_class", key=cls,
                             metric=metric, n=m["n"], mean=m["mean"], std=m["std"]))
    with open(os.path.join(d, "aggregates.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["table", "key", "metric", "n", "mean", "std"])
        w.writeheader()
        w.writerows(flat)

    # ---- console summary ------------------------------------------
    def line(m):
        return (f"mean {m['mean']!s:>8}  std {m['std']!s:>7}  n={m['n']}"
                if m["mean"] is not None else "n=0")

    print(f"source: {out['source']}  ({out['n_rows']} rows)\n")
    print("=" * 74)
    print("1. EN, per condition -- intent trend vs self-consistency trend")
    print("   (intent = vs approved short prompt; self = cond1 vs same, "
          "cond2-4 vs enriched Stage-2 prompt)")
    print("=" * 74)
    for c in (1, 2, 3, 4):
        v = part1[c]
        print(f"  cond {c} ({v['condition_name']})  n={v['clip_intent']['n']}")
        print(f"    clip   intent {v['clip_intent']['mean']!s:>8}  "
              f"self {v['clip_selfconsistency']['mean']!s:>8}")
        print(f"    imgrwd intent {v['imagereward_intent']['mean']!s:>8}  "
              f"self {v['imagereward_selfconsistency']['mean']!s:>8}")
    b, f4 = part1[1], part1[4]
    for met, lbl in (("clip_intent", "clip  intent"),
                     ("imagereward_intent", "imgrwd intent"),
                     ("clip_selfconsistency", "clip  self "),
                     ("imagereward_selfconsistency", "imgrwd self ")):
        seq = [part1[c][met]["mean"] for c in (1, 2, 3, 4)]
        direction = ("monotone increasing" if seq == sorted(seq) and seq[-1] > seq[0]
                     else "monotone decreasing" if seq == sorted(seq, reverse=True) and seq[-1] < seq[0]
                     else "flat" if abs(seq[-1] - seq[0]) < 1e-6
                     else "cond4 > cond1 (non-monotone)" if seq[-1] > seq[0]
                     else "cond4 < cond1 (non-monotone)")
        print(f"  {lbl}: {seq}  -> {direction}")

    print("\n" + "=" * 74)
    print("2. cond 4 -- mean by identity_classification (both metrics vs true intent)")
    print("=" * 74)
    for grp in ("EN", "FA", "EN+FA"):
        print(f"  [{grp}]")
        for cls, v in out["part2_cond4_by_identity_class"][grp].items():
            print(f"    {cls:22} clip_intent {line(v['clip_intent'])}")
            print(f"    {'':22} imgrwd_intent {line(v['imagereward_intent'])}")

    print("\n" + "=" * 74)
    print("3. cond 4, FA only -- mean gap (selfconsistency - intent) by class")
    print("=" * 74)
    for cls, v in part3.items():
        print(f"    {cls:22} clip gap   {line(v['clip_gap_self_minus_intent'])}")
        print(f"    {'':22} imgrwd gap {line(v['imagereward_gap_self_minus_intent'])}")

    print(f"\nwrote {d}/aggregates.json  and  aggregates.csv")


if __name__ == "__main__":
    main()

"""TASK 33 Part B -- scorer for completed human-evaluation response CSVs.

Takes N response CSVs (the format `build_human_eval.py`'s response_form.html
/ response_form_template.csv produce: rater_id,item,q1_better_match,
q2_left_recognisable,q3_right_recognisable,notes) plus that run's
answer_key.csv, and reports:
  - per-rater and pooled Left/Right/Neither preference counts (raw screen
    position AND mapped to backbone via the answer key)
  - inter-rater agreement on Q1 (Left/Right/Neither): Fleiss' kappa if >=3
    raters, Cohen's kappa if exactly 2, "not applicable" if 1
  - an exact two-sided binomial test of the pooled backbone-mapped
    preference (Left/Right responses only, Neither excluded) against 50/50
  - a confusion table: human Q2/Q3 identity judgement (mapped to backbone)
    vs. the pipeline verifier's own identity accept/reject on the SAME
    (item, backbone) pairs, read from a verifier verdicts CSV (e.g.
    results/eval/verifier_neutral/<ts>/verdicts.csv, columns include
    item, triposr_accept, hunyuan_accept)

This script does NOT invent, simulate, or collect any response data itself
-- it only scores CSVs that already exist on disk, supplied by the caller.

Usage:
    python3 scripts/eval/score_human_eval.py \\
        --answer-key results/eval/human_eval/<ts>/answer_key.csv \\
        --responses response_R1.csv response_R2.csv [...] \\
        [--verifier-verdicts results/eval/verifier_neutral/<ts>/verdicts.csv] \\
        [--out results/eval/human_eval_scored/<ts>/]

Stdlib + numpy only (numpy for the binomial coefficient sum only; falls back
to math.comb if numpy is unavailable).
"""

import argparse
import csv
import datetime as _dt
import json
import math
import os
from collections import Counter, defaultdict


def read_answer_key(path):
    key = {}
    for r in csv.DictReader(open(path)):
        key[int(r["item"])] = dict(left_backbone=r["left_backbone"],
                                   right_backbone=r["right_backbone"],
                                   object=r["object"], prompt=r["prompt"])
    return key


def read_responses(paths):
    """Returns list of dicts: rater_id, item(int), q1, q2, q3, notes."""
    rows = []
    for p in paths:
        rater_rows = list(csv.DictReader(open(p)))
        for r in rater_rows:
            if not r.get("item"):
                continue
            rows.append(dict(
                rater_id=(r.get("rater_id") or "UNKNOWN").strip() or "UNKNOWN",
                item=int(r["item"]),
                q1=(r.get("q1_better_match") or "").strip(),
                q2=(r.get("q2_left_recognisable") or "").strip().lower(),
                q3=(r.get("q3_right_recognisable") or "").strip().lower(),
                notes=r.get("notes", ""),
                source_file=p,
            ))
    return rows


def binomial_exact_two_sided(k, n, p=0.5):
    if n == 0:
        return float("nan")
    dist = [math.comb(n, i) * (p ** i) * ((1 - p) ** (n - i)) for i in range(n + 1)]
    p_k = dist[k]
    tail = sum(d for d in dist if d <= p_k + 1e-12)
    return min(1.0, tail)


def fleiss_kappa(item_category_counts, categories):
    """item_category_counts: list of dicts {category: count}, one per item,
    all rows must sum to the SAME n (number of raters per item)."""
    n_items = len(item_category_counts)
    n_list = [sum(row.values()) for row in item_category_counts]
    n = n_list[0]
    if any(x != n for x in n_list):
        raise ValueError("Fleiss' kappa requires the same number of raters on every item")
    N = n_items
    p_j = {c: 0 for c in categories}
    for row in item_category_counts:
        for c in categories:
            p_j[c] += row.get(c, 0)
    for c in categories:
        p_j[c] /= (N * n)
    P_i = []
    for row in item_category_counts:
        s = sum(row.get(c, 0) ** 2 for c in categories)
        P_i.append((s - n) / (n * (n - 1))) if n > 1 else P_i.append(0.0)
    P_bar = sum(P_i) / N
    P_e = sum(p_j[c] ** 2 for c in categories)
    if P_e == 1.0:
        return dict(kappa=float("nan"), P_bar=P_bar, P_e=P_e, note="P_e==1, kappa undefined")
    kappa = (P_bar - P_e) / (1 - P_e)
    return dict(kappa=round(kappa, 4), P_bar=round(P_bar, 4), P_e=round(P_e, 4), n_raters=n, n_items=N)


def cohens_kappa(pairs, categories):
    """pairs: list of (rater_a_label, rater_b_label) for the SAME item, same order."""
    n = len(pairs)
    if n == 0:
        return dict(kappa=float("nan"), note="no paired items")
    idx = {c: i for i, c in enumerate(categories)}
    k = len(categories)
    mat = [[0] * k for _ in range(k)]
    for a, b in pairs:
        if a not in idx or b not in idx:
            continue
        mat[idx[a]][idx[b]] += 1
    total = sum(sum(row) for row in mat)
    if total == 0:
        return dict(kappa=float("nan"), note="no scoreable pairs (unrecognised categories)")
    po = sum(mat[i][i] for i in range(k)) / total
    row_marg = [sum(mat[i]) / total for i in range(k)]
    col_marg = [sum(mat[i][j] for i in range(k)) / total for j in range(k)]
    pe = sum(row_marg[i] * col_marg[i] for i in range(k))
    if pe == 1.0:
        return dict(kappa=float("nan"), po=round(po, 4), pe=round(pe, 4), note="pe==1, kappa undefined")
    kappa = (po - pe) / (1 - pe)
    return dict(kappa=round(kappa, 4), po=round(po, 4), pe=round(pe, 4), n=total)


def yn_to_bool(s):
    s = s.strip().lower()
    if s in ("yes", "y", "true", "1"):
        return True
    if s in ("no", "n", "false", "0"):
        return False
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answer-key", required=True)
    ap.add_argument("--responses", nargs="+", required=True)
    ap.add_argument("--verifier-verdicts", default=None,
                    help="CSV with columns item,triposr_accept,hunyuan_accept "
                         "(e.g. results/eval/verifier_neutral/<ts>/verdicts.csv)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    key = read_answer_key(args.answer_key)
    rows = read_responses(args.responses)
    raters = sorted(set(r["rater_id"] for r in rows))
    n_raters = len(raters)

    if not rows:
        raise SystemExit("[score_human_eval] no response rows found in the given CSVs.")

    # ---- per-rater and pooled Q1 preference (raw screen position) ----
    per_rater_q1 = {r: Counter() for r in raters}
    pooled_q1 = Counter()
    # mapped to backbone
    per_rater_backbone_pref = {r: Counter() for r in raters}
    pooled_backbone_pref = Counter()

    for row in rows:
        it = row["item"]
        if it not in key:
            continue
        q1 = row["q1"]
        if q1 not in ("Left", "Right", "Neither", ""):
            q1 = q1.capitalize() if q1.lower() in ("left", "right", "neither") else q1
        if q1 in ("Left", "Right", "Neither"):
            per_rater_q1[row["rater_id"]][q1] += 1
            pooled_q1[q1] += 1
            if q1 == "Neither":
                per_rater_backbone_pref[row["rater_id"]]["neither"] += 1
                pooled_backbone_pref["neither"] += 1
            else:
                side_backbone = key[it]["left_backbone"] if q1 == "Left" else key[it]["right_backbone"]
                per_rater_backbone_pref[row["rater_id"]][side_backbone] += 1
                pooled_backbone_pref[side_backbone] += 1

    # ---- binomial test on pooled backbone preference (Neither excluded) ----
    tri = pooled_backbone_pref.get("triposr", 0)
    hun = pooled_backbone_pref.get("hunyuan", 0)
    n_binom = tri + hun
    p_binom = binomial_exact_two_sided(min(tri, hun), n_binom, 0.5) if n_binom > 0 else float("nan")

    # ---- inter-rater agreement on Q1 ----
    agreement = None
    if n_raters >= 3:
        by_item = defaultdict(Counter)
        for row in rows:
            if row["q1"] in ("Left", "Right", "Neither"):
                by_item[row["item"]][row["q1"]] += 1
        rows_for_fleiss = [c for c in by_item.values()]
        try:
            agreement = dict(method="fleiss_kappa", **fleiss_kappa(rows_for_fleiss,
                             ["Left", "Right", "Neither"]))
        except ValueError as e:
            agreement = dict(method="fleiss_kappa", error=str(e))
    elif n_raters == 2:
        by_item = defaultdict(dict)
        for row in rows:
            if row["q1"] in ("Left", "Right", "Neither"):
                by_item[row["item"]][row["rater_id"]] = row["q1"]
        a_id, b_id = raters
        pairs = [(by_item[it][a_id], by_item[it][b_id]) for it in by_item
                if a_id in by_item[it] and b_id in by_item[it]]
        agreement = dict(method="cohens_kappa", raters=[a_id, b_id],
                         **cohens_kappa(pairs, ["Left", "Right", "Neither"]))
    else:
        agreement = dict(method="not_applicable", note="need >=2 raters for inter-rater agreement")

    # ---- human identity (Q2/Q3) vs verifier confusion table ----
    confusion = None
    if args.verifier_verdicts:
        vv = {}
        for r in csv.DictReader(open(args.verifier_verdicts)):
            vv[int(r["item"])] = dict(
                triposr_accept=r["triposr_accept"].strip().lower() in ("true", "1", "yes"),
                hunyuan_accept=r["hunyuan_accept"].strip().lower() in ("true", "1", "yes"),
            )
        conf = Counter()  # (human_yes_bool, verifier_accept_bool) -> count
        n_skipped_no_verdict = 0
        n_skipped_unparseable = 0
        for row in rows:
            it = row["item"]
            if it not in key:
                continue
            for side, qkey in (("left", "q2"), ("right", "q3")):
                backbone = key[it][f"{side}_backbone"]
                human = yn_to_bool(row[qkey])
                if human is None:
                    n_skipped_unparseable += 1
                    continue
                if it not in vv:
                    n_skipped_no_verdict += 1
                    continue
                verifier_accept = vv[it][f"{backbone}_accept"]
                conf[(human, verifier_accept)] += 1
        confusion = dict(
            table={"human_yes_verifier_accept": conf.get((True, True), 0),
                  "human_yes_verifier_reject": conf.get((True, False), 0),
                  "human_no_verifier_accept": conf.get((False, True), 0),
                  "human_no_verifier_reject": conf.get((False, False), 0)},
            n_skipped_unparseable_human_answer=n_skipped_unparseable,
            n_skipped_no_verifier_verdict_for_item=n_skipped_no_verdict,
            verifier_source=args.verifier_verdicts,
        )

    result = dict(
        generated=_dt.datetime.now().isoformat(timespec="seconds"),
        n_raters=n_raters, raters=raters, n_response_rows=len(rows),
        per_rater_q1_raw={r: dict(c) for r, c in per_rater_q1.items()},
        pooled_q1_raw=dict(pooled_q1),
        per_rater_backbone_preference={r: dict(c) for r, c in per_rater_backbone_pref.items()},
        pooled_backbone_preference=dict(pooled_backbone_pref),
        binomial_test_vs_50_50=dict(triposr=tri, hunyuan=hun, n=n_binom, p_exact=p_binom),
        inter_rater_agreement=agreement,
        human_vs_verifier_confusion=confusion,
    )

    out_dir = args.out or os.path.join(os.path.dirname(args.answer_key), "..", "..",
                                       "human_eval_scored", _dt.datetime.now().strftime("%Y%m%d-%H%M%S"))
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "score_report.json"), "w") as f:
        json.dump(result, f, indent=2)

    print(json.dumps(result, indent=2))
    print(f"\n[score_human_eval] wrote {out_dir}/score_report.json")


if __name__ == "__main__":
    main()

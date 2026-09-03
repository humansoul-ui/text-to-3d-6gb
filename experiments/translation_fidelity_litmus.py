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

import csv
import datetime as _dt
import json
import os
import subprocess
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "pipeline", "prompt_refiner"))
import refine  # noqa: E402
from refine import load_model, translation_fidelity_check  # noqa: E402

# Decoding in translation_fidelity_check is greedy (do_sample=False, no
# temperature/top_p/top_k) -> deterministic; this seed is belt-and-suspenders
# for reproducibility and is recorded in meta.json. NOT a change to the litmus
# logic, prompt, or the pre-committed adoption criterion.
SEED = 42
OUT_ROOT = os.path.join(PROJECT_ROOT, "results", "eval", "task9_translation_selfcheck")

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


CRITERION = ("ADOPT iff  all 5 reliable cases -> flagged reliable "
             "(0 false positives)  AND  >= 5 of 7 unreliable cases -> "
             "flagged unreliable.")


def _git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()
    except Exception:
        return None


def _persist(records, rel_ok, n_rel, unrel_ok, n_unrel, adopt):
    ts = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = os.path.join(OUT_ROOT, ts)
    os.makedirs(out_dir, exist_ok=True)

    csv_path = os.path.join(out_dir, "per_case.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=[
            "case_id", "persian", "stage1_translation", "is_correct_reference",
            "model_verdict", "detected", "model_raw_answer"])
        w.writeheader()
        for rec in records:
            w.writerow(rec)

    meta = {
        "task": "Task 9 -- Stage-1 translation-fidelity self-check litmus (PRIMARY, 12-item Week-3 dev set)",
        "generated": _dt.datetime.now().isoformat(timespec="seconds"),
        "seed": SEED,
        "decoding": "greedy (do_sample=False, num_beams=1, repetition_penalty=1.2, "
                    "no temperature/top_p/top_k) -- deterministic; seed is belt-and-suspenders",
        "model_path": refine.MODEL_ID,
        "criterion_verbatim": CRITERION,
        "commit": _git_commit(),
        "counts": {
            "reliable_flagged_reliable": f"{rel_ok}/{n_rel}",
            "unreliable_flagged_unreliable": f"{unrel_ok}/{n_unrel}",
        },
        "criterion_met": bool(adopt),
        "decision": "ADOPT" if adopt else "DO NOT ADOPT",
        "note": "The reject decision was pre-committed; any result in this region "
                "fails the criterion. Not re-run to chase a prior figure; single run.",
    }
    with open(os.path.join(out_dir, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)

    fp = ("all 5 reliable flagged reliable" if rel_ok == n_rel
          else f"only {rel_ok}/{n_rel} reliable flagged reliable")
    with open(os.path.join(out_dir, "results.md"), "w", encoding="utf-8") as fh:
        fh.write(
            f"# Task 9 -- translation-fidelity self-check litmus (re-run, seed {SEED})\n\n"
            f"PRIMARY test: the 12-item Week-3 Persian dev set with the stored\n"
            f"Stage-1 translations. Model: `{refine.MODEL_ID}`. Commit "
            f"`{meta['commit']}`.\n\n"
            f"Pre-committed criterion (unchanged): {CRITERION}\n\n"
            f"## Counts\n\n"
            f"| check | result | required |\n|---|---|---|\n"
            f"| reliable cases flagged reliable (no false positives) | "
            f"**{rel_ok}/{n_rel}** | {n_rel}/{n_rel} |\n"
            f"| unreliable cases flagged unreliable (detected) | "
            f"**{unrel_ok}/{n_unrel}** | >= 5/{n_unrel} |\n\n"
            f"## Decision\n\n"
            f"Criterion met: **{'YES' if adopt else 'NO'}** -> "
            f"**{'ADOPT' if adopt else 'DO NOT ADOPT'}** "
            f"the translation-fidelity self-check.\n\n"
            f"({fp}; {unrel_ok}/{n_unrel} of the incorrect translations detected.)\n\n"
            f"Per-case data: `per_case.csv`. Run once, seed {SEED}; decoding is "
            f"greedy/deterministic. The reject decision was pre-committed and any "
            f"result in this region fails it.\n")

    print(f"\n[persisted] {out_dir}/{{per_case.csv,meta.json,results.md}}")


def main():
    import torch
    from transformers import set_seed
    set_seed(SEED)
    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}   seed: {SEED}")
    tok, model = load_model(device)
    print("model loaded.\n")

    records = []   # persistence only -- does not feed the adoption decision

    # ---------- PRIMARY: 12-item dev set ----------
    print("=" * 78)
    print("PRIMARY -- 12-item Week-3 dev set (drives the adoption decision)")
    print("=" * 78)
    rows = []
    for cid, raw, tr, label in DEV:
        r = translation_fidelity_check(tok, model, raw, tr)
        f = flag(r["reliable"])
        rows.append((cid, label, f, r["raw_answer"]))
        records.append({
            "case_id": cid,
            "persian": raw,
            "stage1_translation": tr,
            "is_correct_reference": (label == "reliable"),
            "model_verdict": ("Yes" if r["reliable"] is True
                              else "No" if r["reliable"] is False
                              else "unparseable"),
            "model_raw_answer": r["raw_answer"],
            "detected": (r["reliable"] is False),   # flagged as NOT preserving the object
        })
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

    # ---------- persist the PRIMARY result (artefact for the write-up) ----------
    _persist(records, rel_ok, n_rel, unrel_ok, n_unrel, adopt)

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

"""Task 6 step 3a: re-verify the 20 already-completed Patch #11 sweep items
(A01-A12, B01-B07) with the NEW binary-identity verify.py, using their CACHED
renders + prompt artifacts -- no full-pipeline re-run.

Those 20 were verified under the broken 16-option multiple-choice verifier
(everything -> "chair"), so their recorded accept/reject is invalid.

For each run dir this replays the verify loop over the cached iterations:
  verify(iter0)  -> accept? final = accept @ iter0 (iters_used = 1)
                 -> else verify(iter1) -> accept? final = accept @ iter1
                                       -> else final = reject (iters_used = 2)
(B06 accepted at iter0 originally and has only iter0 -- handled.)

Fidelity note: iter1's refined prompt + renders were produced by a REVISE pass
fed the OLD verifier's rejection reason. Under the new verifier, if iter0 now
PASSES identity, iter1 would never have existed and is simply unused. If iter0
still fails, the REVISE feedback is still "identity problem", so the cached
iter1 renders remain a fair stand-in. This is the same cache-replay limitation
accepted in Task 2's week6 litmus.

Writes `<run_dir>/verify_corrected.json` (sidecar -- does NOT touch the pipeline
`verify.json` / `log.txt`), rewrites the sweep `runs.tsv` marking the 20 items
`*-reverified`, and prints a before/after table.

    envs/mllm/bin/python experiments/task6_reverify_completed_sweep.py

Model loads once; ~15-25 min for ~20 runs x up to 2 iters.
"""

import datetime as _dt
import json
import os
import sys
import time

import torch
from transformers import AutoProcessor, LlavaOnevisionForConditionalGeneration

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "pipeline", "verifier"))
from verify import MODEL_ID, build_montage, verify  # noqa: E402

BASELINE = os.path.join(PROJECT_ROOT, "results", "baseline")
SWEEP_DIR = os.path.join(PROJECT_ROOT, "results", "eval", "patch11_fa_en_sweep",
                         "20260830-091132")
RUNS_TSV = os.path.join(SWEEP_DIR, "runs.tsv")

# (group, item, run_dir_basename) -- the 20 completed before the Task-5 stop.
ITEMS = [
    ("A", 1,  "20260830-091132-triposr-prompt"),
    ("A", 2,  "20260830-091702-triposr-prompt"),
    ("A", 3,  "20260830-092238-triposr-prompt"),
    ("A", 4,  "20260830-092739-triposr-prompt"),
    ("A", 5,  "20260830-093347-triposr-prompt"),
    ("A", 6,  "20260830-093931-triposr-prompt"),
    ("A", 7,  "20260830-094530-triposr-prompt"),
    ("A", 8,  "20260830-095056-triposr-prompt"),
    ("A", 9,  "20260830-095640-triposr-prompt"),
    ("A", 10, "20260830-100215-triposr-prompt"),
    ("A", 11, "20260830-100751-triposr-prompt"),
    ("A", 12, "20260830-084752-triposr-prompt"),   # reused
    ("B", 1,  "20260830-101257-triposr-a-wooden-table"),
    ("B", 2,  "20260830-101810-triposr-a-single-seat-sofa"),
    ("B", 3,  "20260830-102337-triposr-a-single-bed"),
    ("B", 4,  "20260830-174048-triposr-a-plate"),
    ("B", 5,  "20260830-174802-triposr-a-ceramic-bowl"),
    ("B", 6,  "20260830-175250-triposr-a-blue-teapot"),
    ("B", 7,  "20260830-175554-triposr-an-adjustable-wrench"),
]


def _read(path):
    with open(path, encoding="utf-8") as f:
        return f.read().strip()


def _proxy(run_dir):
    """The attribute/identity proxy run_baseline passes to verify(): the fa->en
    translation for a non-English input, else the raw prompt."""
    tr = os.path.join(run_dir, "iter0", "prompt_translation.txt")
    if os.path.isfile(tr):
        return _read(tr), "translation"
    return _read(os.path.join(run_dir, "prompt_raw.txt")), "raw"


def _orig_final(run_dir):
    lp = os.path.join(run_dir, "log.txt")
    if not os.path.isfile(lp):
        return "?"
    with open(lp, encoding="utf-8", errors="replace") as f:
        log = f.read()
    for ln in log.splitlines():
        if ln.startswith("FINAL:"):
            return "accept" if "accepted" in ln.lower() else "reject"
    return "?"


def main():
    ts = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    if not os.path.isdir(MODEL_ID) or not torch.cuda.is_available():
        print("FAIL: model dir missing or CUDA unavailable")
        return 1
    if not os.path.isfile(RUNS_TSV):
        print(f"FAIL: {RUNS_TSV} not found")
        return 1

    torch.cuda.reset_peak_memory_stats()
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = LlavaOnevisionForConditionalGeneration.from_pretrained(
        MODEL_ID, dtype=torch.float16).to("cuda")
    model.eval()
    print(f"model loaded, reserved {torch.cuda.max_memory_reserved()/1024**2:.0f} MiB\n")

    rows = []
    for group, item, base in ITEMS:
        rd = os.path.join(BASELINE, base)
        proxy, proxy_src = _proxy(rd)
        iters = sorted(d for d in os.listdir(rd)
                       if d.startswith("iter") and os.path.isdir(os.path.join(rd, d)))
        orig = _orig_final(rd)

        per_iter, chosen = [], None
        for k, sub in enumerate(iters):
            itd = os.path.join(rd, sub)
            refined = _read(os.path.join(itd, "prompt_refined.txt"))
            montage, _ = build_montage(os.path.join(itd, "renders"))
            t0 = time.time()
            r = verify(model, processor, montage, refined, proxy)
            per_iter.append({
                "iter": k, "accept": r["accept"],
                "identity_status": r["identity_status"],
                "identity_answer": r["identity_answer"], "object": r["object"],
                "attributes": [(a["attr"], a["kind"], a["passed"]) for a in r["attributes"]],
                "reason": r["reason"], "secs": round(time.time() - t0, 1),
            })
            if r["accept"]:
                chosen = (k, r)
                break
        if chosen is None:
            chosen = (len(iters) - 1, r)   # last iter's result stands

        ck, cr = chosen
        cats = []
        for a in cr["attributes"]:
            if a["kind"] not in cats:
                cats.append(a["kind"])
        corrected = {
            "reverified_by": "task6", "reverified_at": ts,
            "final": "accept" if cr["accept"] else "reject",
            "verify_json_accept": bool(cr["accept"]),
            "iters_used": ck + 1,
            "chosen_iter": ck,
            "identity_status": cr["identity_status"],
            "final_identity_guess": cr["identity_answer"],
            "object": cr["object"],
            "attr_categories_triggered": "+".join(cats) if cats else "none",
            "attribute_pass": bool(cr["attribute_pass"]),
            "proxy": proxy, "proxy_source": proxy_src,
            "reason": cr["reason"],
            "per_iter": per_iter,
            "orig_final_broken_verifier": orig,
        }
        with open(os.path.join(rd, "verify_corrected.json"), "w", encoding="utf-8") as f:
            json.dump(corrected, f, ensure_ascii=False, indent=2)

        rows.append((f"{group}{item:02d}", group, item, base, proxy, orig,
                     corrected["final"], corrected["iters_used"],
                     corrected["identity_status"], corrected["final_identity_guess"],
                     corrected["attr_categories_triggered"], corrected["attribute_pass"]))
        print(f"[{group}{item:02d}] proxy={proxy!r:42} orig={orig:6} -> "
              f"new={corrected['final']:6} (it{corrected['iters_used']}, "
              f"id={corrected['identity_status']}, "
              f"'{corrected['final_identity_guess']}')")

    # ---- rewrite runs.tsv marking these 20 as re-verified -----------------
    with open(RUNS_TSV, encoding="utf-8") as f:
        lines = [ln.rstrip("\n") for ln in f if ln.strip()]
    reverified_dirs = {b for _, _, b in ITEMS}
    out = []
    for ln in lines:
        p = ln.split("\t")
        if len(p) >= 4 and p[2] in reverified_dirs and not p[3].endswith("-reverified"):
            p[3] = p[3] + "-reverified"
        out.append("\t".join(p))
    with open(RUNS_TSV, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")

    # ---- summary --------------------------------------------------------
    with open(os.path.join(SWEEP_DIR, f"reverify_task6_{ts}.json"), "w",
              encoding="utf-8") as f:
        json.dump([dict(zip(
            ["key", "group", "item", "run_dir", "proxy", "orig_final", "new_final",
             "iters_used", "identity_status", "identity_guess",
             "attr_categories", "attribute_pass"], r)) for r in rows],
            f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 100)
    print(f"{'key':4} {'orig':6} {'new':6} {'it':>2} {'id_status':9} "
          f"{'id_answer':28} {'attr_cats':14} {'attr':4}  proxy")
    print("-" * 100)
    a_acc = b_acc = 0
    for key, g, it, base, proxy, orig, new, iu, ids, idg, cats, ap in rows:
        if new == "accept":
            if g == "A":
                a_acc += 1
            else:
                b_acc += 1
        flag = "  <<< CHANGED" if new != orig else ""
        print(f"{key:4} {orig:6} {new:6} {iu:>2} {ids:9} {str(idg)[:28]:28} "
              f"{cats:14} {str(ap):4}  {proxy}{flag}")
    print("-" * 100)
    print(f"corrected accept -- Group A (of 12 completed): {a_acc}   "
          f"Group B (of 7 completed): {b_acc}")
    print(f"VRAM peak reserved: {torch.cuda.max_memory_reserved()/1024**2:.0f} MiB")
    print("\nruns.tsv updated (status -> *-reverified); per-run "
          "verify_corrected.json written.")

    del model
    torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())

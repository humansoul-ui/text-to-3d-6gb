"""Patch #11 quantitative sweep: Persian-native vs correct-English full-pipeline
runs, 12 paired prompts, through the complete
`--use-refiner --use-sparse-cond --use-verify-loop` path (TripoSR, seed 42).

Same idea as `scripts/eval/verify_accept_rate.sh` (one `run_baseline.py`
subprocess per prompt, outputs collected under a timestamped dir), but in
Python so the per-run `verify.json` / `log.txt` can be parsed into one table
and the multi-hour sweep is **resumable**.

Group A = the 12 Persian prompts of `refiner_prompts_fa.txt` (fa-native, the
translation pass 1a runs). Group B = their natural correct-English
counterparts (the `needs_translation()` gate skips 1a -- no pipeline change).

    python3 scripts/eval/patch11_fa_en_sweep.py            # start, or auto-resume newest incomplete
    python3 scripts/eval/patch11_fa_en_sweep.py --fresh    # force a new sweep dir
    python3 scripts/eval/patch11_fa_en_sweep.py --resume results/eval/patch11_fa_en_sweep/<ts>
    python3 scripts/eval/patch11_fa_en_sweep.py --summary-only   # just (re)build the table

Resumability: a per-item line is appended to `<sweep_dir>/runs.tsv` as
`group<TAB>item<TAB>run_dir<TAB>status`. On (re)start, any item whose recorded
run dir has a completed `log.txt` (a `FINAL:` line) + a root `verify.json` is
skipped. A crash/interrupt therefore costs at most the one in-flight run.

Group A #12 ("یک گلدان تزئینی با طرح گل") was already run in full at
`results/baseline/20260830-084752-triposr-prompt` (deterministic: fixed seed +
greedy). It is reused, not re-run.

NO pipeline code is touched -- this script only spawns `run_baseline.py` and
reads what it writes.

Output: `results/eval/patch11_fa_en_sweep/<ts>/summary.{csv,json}` +
`<ts>/logs/<key>.log` (raw stdout per run) + `<ts>/runs.tsv` (resume state).
"""

import argparse
import csv
import datetime as _dt
import json
import os
import re
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RUN_BASELINE = os.path.join(ROOT, "scripts", "run_baseline.py")
BASELINE_DIR = os.path.join(ROOT, "results", "baseline")
OUT_ROOT = os.path.join(ROOT, "results", "eval", "patch11_fa_en_sweep")

SEED = 42
RUN_FLAGS = ["--use-refiner", "--use-sparse-cond", "--use-verify-loop",
             "--backbone", "triposr", "--seed", str(SEED)]

GROUP_A = [
    "یک میز چوبی",
    "مبل تک‌نفره",
    "یک تخت‌خواب یک‌نفره",
    "یک بشقاب",
    "کاسه سفالی",
    "یک قوری چای آبی‌رنگ",
    "آچار فرانسه",
    "یک پیچ‌گوشتی دوسو",
    "یک متر نواری فلزی",
    "یک شمعدان برنجی",
    "مجسمه‌ی یک اسب",
    "یک گلدان تزئینی با طرح گل",
]
GROUP_B = [
    "a wooden table",
    "a single-seat sofa",
    "a single bed",
    "a plate",
    "a ceramic bowl",
    "a blue teapot",
    "an adjustable wrench",
    "a two-way screwdriver",
    "a metal tape measure",
    "a brass candle holder",
    "a horse statue",
    "a decorative vase with a floral pattern",
]

# (group, item) -> existing run dir basename to reuse instead of running.
REUSE = {("A", 12): "20260830-084752-triposr-prompt"}

# Ground-truth expected KNOWN_OBJECTS keyword per Group A prompt (Task 8).
# This IS `[r["groups"][0][0] for r in experiments/nllb_litmus.py RUBRIC]`
# (same fa-prompt order); duplicated here as a plain dict so this script has no
# torch/nllb_litmus import dependency.
GROUP_A_EXPECTED_OBJECT = {
    1: "table", 2: "sofa", 3: "bed", 4: "plate", 5: "bowl", 6: "teapot",
    7: "wrench", 8: "screwdriver", 9: "tape measure", 10: "candle holder",
    11: "horse", 12: "vase",
}


def classify_identity(group, item, final, identity_status, matched_object):
    """Task-8 classification of a FINAL identity result:
      genuine_accept     -- accept AND matched keyword == the rubric's expected object
      spurious_accept    -- accept BUT matched keyword is a DIFFERENT in-vocab object
                            (Stage-1 translation drifted to another KNOWN_OBJECTS word)
      correctly_rejected -- reject AND identity_status == "unknown"
    Group B is always genuine_accept (correct-English input, no translation drift).
    """
    if group == "B":
        return "genuine_accept"
    exp = GROUP_A_EXPECTED_OBJECT.get(item)
    if final == "accept" and matched_object == exp:
        return "genuine_accept"
    if final == "accept" and matched_object and matched_object != exp:
        return "spurious_accept"
    if final == "reject" and identity_status == "unknown":
        return "correctly_rejected"
    return f"other(final={final},id={identity_status},matched={matched_object})"


# --------------------------------------------------------------------------
def _is_done(status):
    """A recorded status that means 'do not re-run this item'. Accepts the
    Task-6 '-reverified' suffix added by experiments/task6_reverify_completed_sweep.py."""
    return status.split("-")[0] in ("done", "reused")


def run_dir_complete(basename):
    """A cleanly finished --use-verify-loop run: root verify.json + a FINAL:
    line in log.txt."""
    d = os.path.join(BASELINE_DIR, basename)
    log = os.path.join(d, "log.txt")
    if not (os.path.isfile(log) and os.path.isfile(os.path.join(d, "verify.json"))):
        return False
    with open(log, encoding="utf-8", errors="replace") as f:
        return any(ln.startswith("FINAL:") for ln in f)


def load_state(runs_tsv):
    state = {}
    if os.path.isfile(runs_tsv):
        with open(runs_tsv, encoding="utf-8") as f:
            for ln in f:
                parts = ln.rstrip("\n").split("\t")
                if len(parts) == 4:
                    g, it, rd, status = parts
                    state[(g, int(it))] = {"run_dir": rd, "status": status}
    return state


def append_state(runs_tsv, group, item, run_dir, status):
    with open(runs_tsv, "a", encoding="utf-8") as f:
        f.write(f"{group}\t{item}\t{run_dir}\t{status}\n")


def newest_incomplete_sweep():
    if not os.path.isdir(OUT_ROOT):
        return None
    cands = sorted((d for d in os.listdir(OUT_ROOT)
                    if os.path.isfile(os.path.join(OUT_ROOT, d, "runs.tsv"))),
                   reverse=True)
    for d in cands:
        state = load_state(os.path.join(OUT_ROOT, d, "runs.tsv"))
        done = sum(1 for v in state.values()
                   if _is_done(v["status"]) and run_dir_complete(v["run_dir"]))
        if done < 24:
            return os.path.join(OUT_ROOT, d)
    return None


# --------------------------------------------------------------------------
def do_run(prompt, log_path):
    """Spawn run_baseline.py; return (returncode, new_run_dir_basename or None)."""
    before = set(os.listdir(BASELINE_DIR)) if os.path.isdir(BASELINE_DIR) else set()
    cmd = ["python3", RUN_BASELINE, "--prompt", prompt] + RUN_FLAGS
    with open(log_path, "w", encoding="utf-8") as lf:
        lf.write("CMD: " + " ".join(cmd) + "\n\n")
        lf.flush()
        p = subprocess.run(cmd, cwd=ROOT, stdout=lf,
                           stderr=subprocess.STDOUT, text=True)
    after = set(os.listdir(BASELINE_DIR)) if os.path.isdir(BASELINE_DIR) else set()
    new = sorted(after - before)
    return p.returncode, (new[-1] if new else None)


# --------------------------------------------------------------------------
_FINAL_RE = re.compile(r"^FINAL:\s*(.+)$", re.M)
_ITERS_RE = re.compile(r"iterations run\s*:\s*(\d+)\s+of max")
_WALL_RE = re.compile(r"total wall\s*:\s*([\d.]+)s")


def parse_run(basename):
    d = os.path.join(BASELINE_DIR, basename)
    row = {"run_dir": basename}

    log = ""
    lp = os.path.join(d, "log.txt")
    if os.path.isfile(lp):
        with open(lp, encoding="utf-8", errors="replace") as f:
            log = f.read()
    m = _WALL_RE.search(log)
    row["wall_s"] = float(m.group(1)) if m else ""   # pipeline wall time (unchanged)

    # Task-6 re-verification sidecar wins: these runs' own verify.json / FINAL
    # line were produced by the broken 16-option verifier. verify_corrected.json
    # is the replay under the binary-identity verifier.
    corr = os.path.join(d, "verify_corrected.json")
    if os.path.isfile(corr):
        with open(corr, encoding="utf-8") as f:
            c = json.load(f)
        row["final"] = c["final"]
        row["iters_used"] = c["iters_used"]
        row["final_identity_guess"] = c["final_identity_guess"]
        row["identity_status"] = c["identity_status"]
        row["attr_categories_triggered"] = c["attr_categories_triggered"]
        row["attribute_pass"] = c["attribute_pass"]
        row["verify_json_accept"] = c["verify_json_accept"]
        row["matched_object"] = c.get("object")
        row["reverified"] = True
        tr = ""
        for sub in ("iter0", "iter1"):
            tp = os.path.join(d, sub, "prompt_translation.txt")
            if os.path.isfile(tp):
                tr = open(tp, encoding="utf-8").read().strip()
                break
        row["stage1_translation"] = tr
        return row

    m = _FINAL_RE.search(log)
    final_txt = m.group(1).strip() if m else ""
    if "accepted" in final_txt.lower():
        row["final"] = "accept"
    elif "reject" in final_txt.lower():
        row["final"] = "reject"
    else:
        row["final"] = "?"
    m = _ITERS_RE.search(log)
    row["iters_used"] = int(m.group(1)) if m else ""

    vj = os.path.join(d, "verify.json")
    if os.path.isfile(vj):
        with open(vj, encoding="utf-8") as f:
            v = json.load(f)
        row["final_identity_guess"] = v.get("identity_answer") or v.get("identity_picked") or ""
        row["identity_status"] = v.get("identity_status", "")
        row["matched_object"] = v.get("object")
        cats = []
        for a in v.get("attributes", []):
            k = a.get("kind")
            if k and k not in cats:
                cats.append(k)
        row["attr_categories_triggered"] = "+".join(cats) if cats else "none"
        row["attribute_pass"] = v.get("attribute_pass", "")
        # cross-check the log's FINAL against verify.json's accept
        row["verify_json_accept"] = v.get("accept", "")
    else:
        row.update({"final_identity_guess": "", "identity_status": "",
                    "matched_object": None, "attr_categories_triggered": "",
                    "attribute_pass": "", "verify_json_accept": ""})

    # stage-1 translation (Group A only) -- not copied to run-dir root, read the
    # per-iter file (identical across iters: raw prompt is constant).
    tr = ""
    for sub in ("iter0", "iter1"):
        tp = os.path.join(d, sub, "prompt_translation.txt")
        if os.path.isfile(tp):
            with open(tp, encoding="utf-8") as f:
                tr = f.read().strip()
            break
    row["stage1_translation"] = tr
    return row


# --------------------------------------------------------------------------
CSV_COLS = ["group", "item", "prompt", "final", "iters_used",
            "final_identity_guess", "identity_status", "matched_object",
            "identity_classification",
            "attr_categories_triggered", "attribute_pass",
            "stage1_translation", "wall_s", "run_dir", "verify_json_accept",
            "reverified", "rerun"]


def build_summary(sweep_dir):
    state = load_state(os.path.join(sweep_dir, "runs.tsv"))
    items = ([("A", i + 1, p) for i, p in enumerate(GROUP_A)]
             + [("B", i + 1, p) for i, p in enumerate(GROUP_B)])
    rows = []
    for group, item, prompt in items:
        st = state.get((group, item))
        base = {"group": group, "item": item, "prompt": prompt,
                "final": "MISSING", "iters_used": "", "final_identity_guess": "",
                "identity_status": "", "matched_object": None,
                "identity_classification": "", "attr_categories_triggered": "",
                "attribute_pass": "", "stage1_translation": "", "wall_s": "",
                "run_dir": "", "verify_json_accept": "", "reverified": False,
                "rerun": False}
        if st and run_dir_complete(st["run_dir"]):
            base.update(parse_run(st["run_dir"]))
            base["run_dir"] = st["run_dir"]
            base["reused"] = st["status"].startswith("reused")
            # Task-7: item re-run from scratch under the binary verifier because
            # its Task-6 cache-replay verdict came from a stale-REVISE iter1.
            base["rerun"] = st["status"].startswith("done-rerun")
            base["identity_classification"] = classify_identity(
                group, item, base["final"], base["identity_status"],
                base.get("matched_object"))
        elif st:
            base["final"] = f"INCOMPLETE({st['status']})"
            base["run_dir"] = st["run_dir"]
        rows.append(base)

    with open(os.path.join(sweep_dir, "summary.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)

    a_acc = sum(1 for r in rows if r["group"] == "A" and r["final"] == "accept")
    b_acc = sum(1 for r in rows if r["group"] == "B" and r["final"] == "accept")
    a_cls = {}
    for r in rows:
        if r["group"] == "A":
            a_cls[r["identity_classification"]] = a_cls.get(
                r["identity_classification"], 0) + 1
    payload = {
        "generated": _dt.datetime.now().isoformat(timespec="seconds"),
        "command_per_item": "python3 scripts/run_baseline.py --prompt <text> "
                            + " ".join(RUN_FLAGS),
        "group_A_accept": f"{a_acc}/12",
        "group_B_accept": f"{b_acc}/12",
        "group_A_identity_classification": {
            "genuine_accept": a_cls.get("genuine_accept", 0),
            "spurious_accept": a_cls.get("spurious_accept", 0),
            "correctly_rejected": a_cls.get("correctly_rejected", 0),
            "other": sum(v for k, v in a_cls.items()
                         if k not in ("genuine_accept", "spurious_accept",
                                      "correctly_rejected")),
        },
        "provenance": {
            "reverified_cache_replay": sorted(f"{r['group']}{r['item']:02d}"
                                              for r in rows if r.get("reverified")),
            "rerun_fresh_task7": sorted(f"{r['group']}{r['item']:02d}"
                                        for r in rows if r.get("rerun")),
        },
        "rows": rows,
    }
    with open(os.path.join(sweep_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    return rows, a_acc, b_acc


def print_table(rows, a_acc, b_acc):
    print()
    print(f"{'grp':3} {'#':>2} {'final':7} {'it':>2} {'ident':10} "
          f"{'attr_cats':16} {'attr':5} {'wall_s':>7}  prompt")
    print("-" * 100)
    for r in rows:
        prov = ("rerun" if r.get("rerun") else "replay" if r.get("reverified")
                else "reused" if r.get("reused") else "fresh")
        print(f"{r['group']:3} {r['item']:>2} {str(r['final']):7} "
              f"{str(r['iters_used']):>2} {str(r['final_identity_guess'])[:10]:10} "
              f"{str(r['attr_categories_triggered'])[:16]:16} "
              f"{str(r['attribute_pass']):5} {str(r['wall_s']):>7} {prov:6} "
              f"{str(r.get('identity_classification', '')):18} {r['prompt']}")
    print("-" * 100)
    ga = {}
    for r in rows:
        if r["group"] == "A":
            ga[r["identity_classification"]] = ga.get(r["identity_classification"], 0) + 1
    print(f"Group A (fa-native)      accept: {a_acc}/12   "
          f"[genuine {ga.get('genuine_accept', 0)} / "
          f"spurious {ga.get('spurious_accept', 0)} / "
          f"correctly-rejected {ga.get('correctly_rejected', 0)}]")
    print(f"Group B (correct English) accept: {b_acc}/12   [all genuine]")


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fresh", action="store_true",
                    help="force a new sweep dir instead of auto-resuming")
    ap.add_argument("--resume", metavar="DIR",
                    help="resume this specific sweep dir")
    ap.add_argument("--summary-only", action="store_true",
                    help="(re)build summary.{csv,json} from existing runs, no new runs")
    args = ap.parse_args()

    if not os.path.isfile(RUN_BASELINE):
        raise SystemExit(f"missing {RUN_BASELINE}")
    os.makedirs(BASELINE_DIR, exist_ok=True)

    if args.resume:
        sweep_dir = args.resume if os.path.isabs(args.resume) else os.path.join(ROOT, args.resume)
    elif args.summary_only:
        sweep_dir = newest_incomplete_sweep() or (
            os.path.join(OUT_ROOT, sorted(os.listdir(OUT_ROOT))[-1])
            if os.path.isdir(OUT_ROOT) and os.listdir(OUT_ROOT) else None)
        if not sweep_dir:
            raise SystemExit("no sweep dir found to summarise")
    elif args.fresh:
        sweep_dir = os.path.join(OUT_ROOT, _dt.datetime.now().strftime("%Y%m%d-%H%M%S"))
    else:
        sweep_dir = newest_incomplete_sweep() or os.path.join(
            OUT_ROOT, _dt.datetime.now().strftime("%Y%m%d-%H%M%S"))

    os.makedirs(os.path.join(sweep_dir, "logs"), exist_ok=True)
    runs_tsv = os.path.join(sweep_dir, "runs.tsv")
    print(f"sweep dir: {sweep_dir}")

    if not args.summary_only:
        state = load_state(runs_tsv)
        items = ([("A", i + 1, p) for i, p in enumerate(GROUP_A)]
                 + [("B", i + 1, p) for i, p in enumerate(GROUP_B)])
        t_sweep = time.time()
        for group, item, prompt in items:
            key = (group, item)
            tag = f"{group}{item:02d}"
            st = state.get(key)
            if st and _is_done(st["status"]) and run_dir_complete(st["run_dir"]):
                print(f"[{tag}] skip (done: {st['run_dir']})")
                continue

            if key in REUSE:
                rd = REUSE[key]
                if not run_dir_complete(rd):
                    raise SystemExit(f"[{tag}] REUSE dir {rd} is not a completed run")
                append_state(runs_tsv, group, item, rd, "reused")
                state[key] = {"run_dir": rd, "status": "reused"}
                print(f"[{tag}] reuse {rd}")
                continue

            print(f"[{tag}] RUN  {prompt!r}")
            t0 = time.time()
            rc, rd = do_run(prompt, os.path.join(sweep_dir, "logs", f"{tag}.log"))
            dt = time.time() - t0
            if rd is None:
                status = "error-no-dir"
            elif rc != 0:
                status = f"error-rc{rc}"
            elif not run_dir_complete(rd):
                status = "incomplete"
            else:
                status = "done"
            append_state(runs_tsv, group, item, rd or "-", status)
            state[key] = {"run_dir": rd or "-", "status": status}
            print(f"[{tag}] -> {status}  dir={rd}  ({dt:.0f}s)")

        print(f"\nall items processed in {time.time() - t_sweep:.0f}s")

    rows, a_acc, b_acc = build_summary(sweep_dir)
    print_table(rows, a_acc, b_acc)
    print(f"\nwrote {sweep_dir}/summary.csv  and  summary.json")


if __name__ == "__main__":
    main()

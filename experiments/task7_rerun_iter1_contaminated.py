"""Task 7: re-run (full pipeline, from scratch) the 8 Patch #11 sweep items whose
re-verified FINAL verdict came from iter1.

Those 8 were cache-replayed in Task 6: verify(iter0) rejected, so the recorded
verdict is iter1's -- but iter1's mesh/render was produced by a refiner REVISE
step fed a reject reason from the OLD broken 16-option verifier ("identity fail:
picked chair"), i.e. noise. So iter1's prompt revision (and its mesh) may be
arbitrarily distorted vs what the corrected pipeline would produce. Only a
full fresh run under the current binary-identity verify.py gives a real
second-iteration REVISE reason.

Does NOT touch the 11 iter0-verdict items or B08-B12 (already fresh).

    envs are the pipeline's own; this just spawns scripts/run_baseline.py.
    python3 experiments/task7_rerun_iter1_contaminated.py

Resumable: an item already recorded in runs.tsv as 'done-rerun' with a complete
run dir is skipped. Rewrites runs.tsv (new run_dir, status 'done-rerun') and
rebuilds summary.{csv,json} at the end.
"""

import datetime as _dt
import json
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RUN_BASELINE = os.path.join(ROOT, "scripts", "run_baseline.py")
BASELINE_DIR = os.path.join(ROOT, "results", "baseline")
SWEEP_DIR = os.path.join(ROOT, "results", "eval", "patch11_fa_en_sweep", "20260830-091132")
RUNS_TSV = os.path.join(SWEEP_DIR, "runs.tsv")
LOG_DIR = os.path.join(SWEEP_DIR, "logs")

RUN_FLAGS = ["--use-refiner", "--use-sparse-cond", "--use-verify-loop",
             "--backbone", "triposr", "--seed", "42"]

# (group, item, prompt) -- the 8 iter1-verdict items from Task 6 step 1.
FLAGGED = [
    ("A", 1,  "یک میز چوبی"),
    ("A", 4,  "یک بشقاب"),
    ("A", 5,  "کاسه سفالی"),
    ("A", 6,  "یک قوری چای آبی‌رنگ"),
    ("A", 8,  "یک پیچ‌گوشتی دوسو"),
    ("A", 9,  "یک متر نواری فلزی"),
    ("A", 10, "یک شمعدان برنجی"),
    ("B", 1,  "a wooden table"),
]


def run_dir_complete(basename):
    d = os.path.join(BASELINE_DIR, basename)
    lp = os.path.join(d, "log.txt")
    if not (os.path.isfile(lp) and os.path.isfile(os.path.join(d, "verify.json"))):
        return False
    with open(lp, encoding="utf-8", errors="replace") as f:
        return any(ln.startswith("FINAL:") for ln in f)


def load_runs():
    rows = []
    for ln in open(RUNS_TSV, encoding="utf-8"):
        if ln.strip():
            rows.append(ln.rstrip("\n").split("\t"))
    return rows


def save_runs(rows):
    with open(RUNS_TSV, "w", encoding="utf-8") as f:
        f.write("\n".join("\t".join(r) for r in rows) + "\n")


def main():
    os.makedirs(LOG_DIR, exist_ok=True)
    ts = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    results = []

    for group, item, prompt in FLAGGED:
        tag = f"{group}{item:02d}"
        rows = load_runs()
        cur = next((r for r in rows if r[0] == group and int(r[1]) == item), None)
        if cur and cur[3] == "done-rerun" and run_dir_complete(cur[2]):
            print(f"[{tag}] already re-run ({cur[2]}) -- skip")
            results.append((tag, cur[2], "skipped-existing"))
            continue

        print(f"[{tag}] RUN  {prompt!r}")
        before = set(os.listdir(BASELINE_DIR))
        cmd = ["python3", RUN_BASELINE, "--prompt", prompt] + RUN_FLAGS
        logp = os.path.join(LOG_DIR, f"{tag}_rerun_{ts}.log")
        with open(logp, "w", encoding="utf-8") as lf:
            lf.write("CMD: " + " ".join(cmd) + "\n\n")
            lf.flush()
            rc = subprocess.run(cmd, cwd=ROOT, stdout=lf,
                                stderr=subprocess.STDOUT, text=True).returncode
        new = sorted(set(os.listdir(BASELINE_DIR)) - before)
        rd = new[-1] if new else None
        status = ("done-rerun" if rd and rc == 0 and run_dir_complete(rd)
                  else f"rerun-FAILED(rc{rc},dir={rd})")
        print(f"[{tag}] -> {status}  dir={rd}  log={os.path.relpath(logp, ROOT)}")
        results.append((tag, rd, status))

        # update runs.tsv in place
        rows = load_runs()
        for r in rows:
            if r[0] == group and int(r[1]) == item:
                r[2] = rd or r[2]
                r[3] = status
        save_runs(rows)

    print("\n=== re-run summary ===")
    for tag, rd, status in results:
        print(f"  {tag:4} {status:22} {rd}")

    # rebuild the sweep summary
    print("\n=== rebuilding summary.{csv,json} ===")
    sys.path.insert(0, os.path.join(ROOT, "scripts", "eval"))
    import patch11_fa_en_sweep as S  # noqa: E402
    rows, a_acc, b_acc = S.build_summary(SWEEP_DIR)
    S.print_table(rows, a_acc, b_acc)


if __name__ == "__main__":
    main()

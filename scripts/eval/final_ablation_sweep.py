"""Task 10 Part B -- held-out sweep for the final CLIP Score / ImageReward
ablation table. Produces the render/mesh artifacts + a per-item summary; it
does NOT compute CLIP Score / ImageReward (separate follow-up task).

Held-out prompt set (20 English + their 20 Persian equivalents) -- ZERO overlap
with the Week 3-6 dev set of 12 Persian prompts. Every object is one of the 16
KNOWN_OBJECTS families.

Runs, per `run_baseline.py` (`--backbone triposr --seed 42` always):
  cond 1  baseline               (no flags)
  cond 2  +refiner               --use-refiner
  cond 3  +refiner +sparse-cond  --use-refiner --use-sparse-cond
  cond 4  full                   --use-refiner --use-sparse-cond --use-verify-loop

  * 20 English prompts  x  all 4 conditions        = 80 runs
  * 20 Persian prompts  x  cond 4 only             = 20 runs   (held-out
        confirmation of the Patch #11 Persian-vs-English accept-rate gap)
  total 100 runs.

Resumable exactly like scripts/eval/patch11_fa_en_sweep.py: one line per
(lang,item,cond) appended to `<sweep_dir>/runs.tsv` as
`lang<TAB>item<TAB>cond<TAB>run_dir<TAB>status`; an item whose recorded run dir
has a completed log (a `FINAL:` line for cond 4, or a `DONE  :` line for
cond 1-3) + a mesh.obj is skipped.

    python3 scripts/eval/final_ablation_sweep.py            # start / auto-resume newest incomplete
    python3 scripts/eval/final_ablation_sweep.py --fresh
    python3 scripts/eval/final_ablation_sweep.py --resume results/eval/final_ablation_sweep/<ts>
    python3 scripts/eval/final_ablation_sweep.py --summary-only

Output: `results/eval/final_ablation_sweep/<ts>/summary.{csv,json}` +
`<ts>/logs/<key>.log` + `<ts>/runs.tsv`.

NO pipeline code is touched -- this only spawns run_baseline.py and reads what
it writes.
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
OUT_ROOT = os.path.join(ROOT, "results", "eval", "final_ablation_sweep")

BASE_FLAGS = ["--backbone", "triposr", "--seed", "42"]
CONDITIONS = {
    1: [],
    2: ["--use-refiner"],
    3: ["--use-refiner", "--use-sparse-cond"],
    4: ["--use-refiner", "--use-sparse-cond", "--use-verify-loop"],
}
COND_NAME = {1: "baseline", 2: "+refiner", 3: "+refiner+sparse", 4: "full"}

# 20 held-out prompts. EN[i] and FA[i] are the same object/attributes.
EN_PROMPTS = [
    "a round black metal wall clock",
    "a square wooden wall clock with a geometric pattern",
    "a tall glass candle holder",
    "a black iron candle holder",
    "a tall green ceramic vase",
    "a white vase with a striped pattern",
    "a red leather lounge chair",
    "a folding wooden chair",
    "a yellow plastic tape measure",
    "a plain green alarm clock",
    "a white porcelain teapot with a floral pattern",
    "a bronze horse figurine",
    "a round marble table",
    "a green three-seat fabric sofa",
    "a double bed with a black metal frame",
    "a blue ceramic plate with a geometric pattern",
    "a plain wooden salad bowl",
    "a red pipe wrench",
    "a Phillips screwdriver with a blue handle",
    "a striped ceramic mug",
]
FA_PROMPTS = [
    "یک ساعت دیواری گرد فلزی مشکی",
    "یک ساعت دیواری مربعی چوبی با طرح هندسی",
    "یک شمعدان بلند شیشه‌ای",
    "یک شمعدان آهنی مشکی",
    "یک گلدان بلند سرامیکی سبز",
    "یک گلدان سفید با طرح راه‌راه",
    "یک صندلی راحتی چرمی قرمز",
    "یک صندلی تاشوی چوبی",
    "یک متر نواری پلاستیکی زرد",
    "یک ساعت زنگ‌دار سبز ساده",
    "یک قوری چینی سفید با طرح گل",
    "یک مجسمه‌ی کوچک اسب برنزی",
    "یک میز مرمری گرد",
    "یک مبل سه‌نفره پارچه‌ای سبز",
    "یک تخت‌خواب دونفره با قاب فلزی مشکی",
    "یک بشقاب سرامیکی آبی با طرح هندسی",
    "یک کاسه‌ی سالاد چوبی ساده",
    "یک آچار لوله‌گیر قرمز",
    "یک پیچ‌گوشتی چهارسو با دسته‌ی آبی",
    "یک ماگ سرامیکی راه‌راه",
]
assert len(EN_PROMPTS) == len(FA_PROMPTS) == 20


def work_items():
    items = []
    for i, p in enumerate(EN_PROMPTS, 1):
        for c in (1, 2, 3, 4):
            items.append(("en", i, c, p))
    for i, p in enumerate(FA_PROMPTS, 1):
        items.append(("fa", i, 4, p))
    return items                       # 80 + 20 = 100


# --------------------------------------------------------------------------
def run_dir_complete(basename):
    d = os.path.join(BASELINE_DIR, basename)
    lp = os.path.join(d, "log.txt")
    if not os.path.isfile(lp) or not os.path.isfile(os.path.join(d, "mesh.obj")):
        return False
    with open(lp, encoding="utf-8", errors="replace") as f:
        txt = f.read()
    return ("\nFINAL:" in txt or "\nDONE  :" in txt or txt.startswith("FINAL:")
            or txt.startswith("DONE  :"))


def load_state(runs_tsv):
    state = {}
    if os.path.isfile(runs_tsv):
        for ln in open(runs_tsv, encoding="utf-8"):
            p = ln.rstrip("\n").split("\t")
            if len(p) >= 5:
                state[(p[0], int(p[1]), int(p[2]))] = {"run_dir": p[3], "status": p[4]}
    return state


def append_state(runs_tsv, lang, item, cond, run_dir, status):
    with open(runs_tsv, "a", encoding="utf-8") as f:
        f.write(f"{lang}\t{item}\t{cond}\t{run_dir}\t{status}\n")


def _is_done(status):
    return status.split("-")[0] in ("done", "reused")


def newest_incomplete_sweep():
    if not os.path.isdir(OUT_ROOT):
        return None
    for d in sorted(os.listdir(OUT_ROOT), reverse=True):
        rt = os.path.join(OUT_ROOT, d, "runs.tsv")
        if not os.path.isfile(rt):
            continue
        state = load_state(rt)
        done = sum(1 for v in state.values()
                   if _is_done(v["status"]) and run_dir_complete(v["run_dir"]))
        if done < 100:
            return os.path.join(OUT_ROOT, d)
    return None


def do_run(prompt, cond, log_path):
    before = set(os.listdir(BASELINE_DIR)) if os.path.isdir(BASELINE_DIR) else set()
    cmd = (["python3", RUN_BASELINE, "--prompt", prompt]
           + BASE_FLAGS + CONDITIONS[cond])
    with open(log_path, "w", encoding="utf-8") as lf:
        lf.write("CMD: " + " ".join(cmd) + "\n\n")
        lf.flush()
        rc = subprocess.run(cmd, cwd=ROOT, stdout=lf,
                            stderr=subprocess.STDOUT, text=True).returncode
    after = set(os.listdir(BASELINE_DIR)) if os.path.isdir(BASELINE_DIR) else set()
    new = sorted(after - before)
    return rc, (new[-1] if new else None)


# --------------------------------------------------------------------------
_FINAL_RE = re.compile(r"^FINAL:\s*(.+)$", re.M)
_ITERS_RE = re.compile(r"iterations run\s*:\s*(\d+)\s+of max")
_WALL_RE = re.compile(r"total wall\s*:\s*([\d.]+)s")


def parse_run(basename, cond):
    d = os.path.join(BASELINE_DIR, basename)
    row = {"run_dir": basename}
    log = ""
    lp = os.path.join(d, "log.txt")
    if os.path.isfile(lp):
        log = open(lp, encoding="utf-8", errors="replace").read()
    m = _WALL_RE.search(log)
    row["wall_s"] = float(m.group(1)) if m else ""

    # stage-1 translation (Persian items only; cond 4 -> iter0/, cond 2/3 -> root)
    tr = ""
    for cand in (os.path.join(d, "iter0", "prompt_translation.txt"),
                 os.path.join(d, "prompt_translation.txt")):
        if os.path.isfile(cand):
            tr = open(cand, encoding="utf-8").read().strip()
            break
    row["stage1_translation"] = tr

    if cond != 4:
        row.update({"final": "n/a", "iters_used": "n/a",
                    "final_identity_guess": "n/a", "identity_status": "n/a",
                    "attr_categories_triggered": "n/a", "attribute_pass": "n/a",
                    "verify_json_accept": "n/a"})
        return row

    m = _FINAL_RE.search(log)
    ft = m.group(1).strip().lower() if m else ""
    row["final"] = "accept" if "accepted" in ft else "reject" if "reject" in ft else "?"
    m = _ITERS_RE.search(log)
    row["iters_used"] = int(m.group(1)) if m else ""
    vj = os.path.join(d, "verify.json")
    if os.path.isfile(vj):
        v = json.load(open(vj, encoding="utf-8"))
        row["final_identity_guess"] = v.get("identity_answer") or v.get("identity_picked") or ""
        row["identity_status"] = v.get("identity_status", "")
        cats = []
        for a in v.get("attributes", []):
            if a.get("kind") and a["kind"] not in cats:
                cats.append(a["kind"])
        row["attr_categories_triggered"] = "+".join(cats) if cats else "none"
        row["attribute_pass"] = v.get("attribute_pass", "")
        row["verify_json_accept"] = v.get("accept", "")
    else:
        row.update({"final_identity_guess": "", "identity_status": "",
                    "attr_categories_triggered": "", "attribute_pass": "",
                    "verify_json_accept": ""})
    return row


CSV_COLS = ["lang", "item", "cond", "cond_name", "prompt", "final", "iters_used",
            "final_identity_guess", "identity_status",
            "attr_categories_triggered", "attribute_pass",
            "stage1_translation", "wall_s", "run_dir", "verify_json_accept"]


def build_summary(sweep_dir):
    state = load_state(os.path.join(sweep_dir, "runs.tsv"))
    rows = []
    for lang, item, cond, prompt in work_items():
        base = {"lang": lang, "item": item, "cond": cond,
                "cond_name": COND_NAME[cond], "prompt": prompt,
                "final": "MISSING", "iters_used": "", "final_identity_guess": "",
                "identity_status": "", "attr_categories_triggered": "",
                "attribute_pass": "", "stage1_translation": "", "wall_s": "",
                "run_dir": "", "verify_json_accept": ""}
        st = state.get((lang, item, cond))
        if st and run_dir_complete(st["run_dir"]):
            base.update(parse_run(st["run_dir"], cond))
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

    def acc(lang, cond):
        sub = [r for r in rows if r["lang"] == lang and r["cond"] == cond]
        return sum(1 for r in sub if r["final"] == "accept"), len(sub)

    def done(lang, cond):
        sub = [r for r in rows if r["lang"] == lang and r["cond"] == cond]
        return sum(1 for r in sub if r["run_dir"] and not str(r["final"]).startswith(
            ("MISSING", "INCOMPLETE"))), len(sub)

    en4_a, en4_n = acc("en", 4)
    fa4_a, fa4_n = acc("fa", 4)
    payload = {
        "generated": _dt.datetime.now().isoformat(timespec="seconds"),
        "conditions": {str(k): "run_baseline.py " + " ".join(BASE_FLAGS + v)
                       for k, v in CONDITIONS.items()},
        "artifacts_done": {f"{lang}_cond{c}": done(lang, c)
                           for lang in ("en", "fa") for c in (1, 2, 3, 4)
                           if not (lang == "fa" and c != 4)},
        "accept_cond4_en": f"{en4_a}/{en4_n}",
        "accept_cond4_fa": f"{fa4_a}/{fa4_n}",
        "rows": rows,
    }
    with open(os.path.join(sweep_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return rows, payload


def print_summary(rows, payload):
    print()
    hdr = (f"{'key':10} {'cond':16} {'final':7} {'it':>2} {'ident':10} "
           f"{'attr_cats':16} {'ap':5} {'wall_s':>8}  prompt")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        key = f"{r['lang']}{r['item']:02d}c{r['cond']}"
        print(f"{key:10} {r['cond_name']:16} {str(r['final']):7} "
              f"{str(r['iters_used']):>2} {str(r['final_identity_guess'])[:10]:10} "
              f"{str(r['attr_categories_triggered'])[:16]:16} "
              f"{str(r['attribute_pass']):5} {str(r['wall_s']):>8}  {r['prompt']}")
    print("-" * len(hdr))
    print("artifacts completed:", json.dumps(payload["artifacts_done"]))
    print(f"cond-4 accept  --  English: {payload['accept_cond4_en']}   "
          f"Persian: {payload['accept_cond4_fa']}")


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--resume", metavar="DIR")
    ap.add_argument("--summary-only", action="store_true")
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
            raise SystemExit("no sweep dir to summarise")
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
        items = work_items()
        t0 = time.time()
        for n, (lang, item, cond, prompt) in enumerate(items, 1):
            key = (lang, item, cond)
            tag = f"{lang}{item:02d}c{cond}"
            st = state.get(key)
            if st and _is_done(st["status"]) and run_dir_complete(st["run_dir"]):
                print(f"[{n:3}/100 {tag}] skip (done: {st['run_dir']})")
                continue
            print(f"[{n:3}/100 {tag}] RUN {COND_NAME[cond]:16} {prompt!r}")
            ts0 = time.time()
            rc, rd = do_run(prompt, cond, os.path.join(sweep_dir, "logs", f"{tag}.log"))
            if rd is None:
                status = "error-no-dir"
            elif rc != 0:
                status = f"error-rc{rc}"
            elif not run_dir_complete(rd):
                status = "incomplete"
            else:
                status = "done"
            append_state(runs_tsv, lang, item, cond, rd or "-", status)
            state[key] = {"run_dir": rd or "-", "status": status}
            print(f"[{n:3}/100 {tag}] -> {status}  dir={rd}  ({time.time()-ts0:.0f}s)")
        print(f"\nall 100 items processed in {time.time()-t0:.0f}s")

    rows, payload = build_summary(sweep_dir)
    print_summary(rows, payload)
    print(f"\nwrote {sweep_dir}/summary.csv  and  summary.json")


if __name__ == "__main__":
    main()

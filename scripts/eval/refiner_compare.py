"""Week-3 test (d): cheap raw-vs-refined qualitative comparison at pipeline stage (2).

For every prompt in scripts/eval/refiner_prompts.txt:
  1. refine it (one batched pass through envs/refiner, model loaded once)
  2. run stage (2) SD-Turbo TWICE -- once on the raw prompt, once on the refined
     sentence -- seed 42 both times (the project's fixed seed)
  3. lay all pairs out in one contact sheet

Only stage (2) is run here (t2i is cheap); the full pipeline + geometry check is
run separately for just 5 of these prompts. Stdlib-only orchestrator: every heavy
step is a subprocess in the right venv, exactly like scripts/run_baseline.py.

    python3 scripts/eval/refiner_compare.py
    python3 scripts/eval/refiner_compare.py --limit 4      # quick smoke

Output: results/eval/refiner_week3/<timestamp>/
    pairs.jsonl            one row per prompt: raw, refined, fallback, dir
    <NN>_<slug>/raw.png
    <NN>_<slug>/refined.png
    contact_sheet.png
    refined.jsonl          verbatim refiner batch output
"""

import argparse
import datetime as _dt
import json
import os
import re
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
REFINER_PY = os.path.join(ROOT, "envs", "refiner", "bin", "python")
SDTURBO_PY = os.path.join(ROOT, "envs", "sdturbo", "bin", "python")
REFINE = os.path.join(ROOT, "pipeline", "prompt_refiner", "refine.py")
T2I = os.path.join(ROOT, "pipeline", "t2i", "generate.py")
CONTACT = os.path.join(ROOT, "scripts", "eval", "_contact_sheet.py")
PROMPTS = os.path.join(ROOT, "scripts", "eval", "refiner_prompts.txt")
SEED = 42


def _slug(s, n=32):
    s = re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")
    return s[:n] or "p"


def _run(cmd):
    print("  $", " ".join(cmd[-4:]))
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if p.returncode != 0:
        sys.stdout.write(p.stdout)
        sys.stderr.write(p.stderr)
        raise SystemExit(f"command failed ({p.returncode}): {' '.join(cmd)}")
    return p.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="only first N prompts (0 = all)")
    ap.add_argument("--prompts", default=PROMPTS, help="prompts file (default: refiner_prompts.txt)")
    args = ap.parse_args()
    prompts_path = args.prompts

    for py in (REFINER_PY, SDTURBO_PY):
        if not os.path.exists(py):
            raise SystemExit(f"missing interpreter: {py}")

    prompts = [l.strip() for l in open(prompts_path, encoding="utf-8")
               if l.strip() and not l.lstrip().startswith("#")]
    if args.limit:
        prompts = prompts[:args.limit]

    ts = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = os.path.join(ROOT, "results", "eval", "refiner_week3", ts)
    os.makedirs(out_dir, exist_ok=True)

    # 1. refine all prompts in one batched pass -------------------------------
    batch_in = os.path.join(out_dir, "_prompts_in.txt")
    refined_jsonl = os.path.join(out_dir, "refined.jsonl")
    with open(batch_in, "w", encoding="utf-8") as f:
        f.write("\n".join(prompts) + "\n")
    print(f"[1/3] refining {len(prompts)} prompts (envs/refiner, model loads once)...")
    _run([REFINER_PY, REFINE, "--batch-in", batch_in, "--batch-out", refined_jsonl])
    refined = [json.loads(l) for l in open(refined_jsonl, encoding="utf-8")]

    # 2. stage (2) twice per prompt -----------------------------------------
    print(f"[2/3] stage (2) SD-Turbo x2 per prompt (seed={SEED})...")
    rows = []
    for i, rec in enumerate(refined, 1):
        raw, ref = rec["raw"], rec["refined"]
        sub = f"{i:02d}_{_slug(raw)}"
        d = os.path.join(out_dir, sub)
        os.makedirs(d, exist_ok=True)
        print(f"  ({i}/{len(refined)}) {raw!r}")
        _run([SDTURBO_PY, T2I, "--prompt", raw,
              "--output", os.path.join(d, "raw.png"), "--seed", str(SEED)])
        _run([SDTURBO_PY, T2I, "--prompt", ref,
              "--output", os.path.join(d, "refined.png"), "--seed", str(SEED)])
        rows.append({"idx": i, "dir": sub, "raw": raw, "refined": ref,
                     "fallback": rec["fallback"], "reason": rec["reason"]})

    with open(os.path.join(out_dir, "pairs.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 3. contact sheet -----------------------------------------------------
    print("[3/3] contact sheet...")
    print(_run([SDTURBO_PY, CONTACT, out_dir]))

    n_fb = sum(r["fallback"] for r in rows)
    print("#" * 64)
    print(f"done: {len(rows)} prompts, {n_fb} refiner fallback(s)")
    print(f"out : {out_dir}")
    print(f"sheet: {os.path.join(out_dir, 'contact_sheet.png')}")
    print("#" * 64)


if __name__ == "__main__":
    main()

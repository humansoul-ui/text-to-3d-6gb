"""TASK 35 -- third language control (supervisor item G3): French.

French is the POSITIVE CONTROL for the language-gap finding: Latin script,
high-resource. If French passes cleanly where Persian did not, the gap is
about language resource level, not non-English input per se. Mirrors the
Persian arm from Week 6 (final_ablation_sweep.py cond-4 FA rows) exactly,
at condition 4 (refiner + sparse-cond + verify), seed 42, all 20 EN
held-out items translated to French.

SOURCE OF THE FRENCH PROMPTS: hand-translated by the coding assistant
(Claude) in this session -- NOT an independent human or model, and NOT the
pipeline's own stage-1 model (Qwen3-1.7B). This is machine translation
without human verification and is the experiment's main threat to
validity; see fr_source_verification.csv (written before any pipeline run)
for a mechanical per-component audit of every translation.

PIPELINE CODE CHANGE (disclosed): needs_translation() in
pipeline/prompt_refiner/refine.py detects Persian-script Unicode ranges
ONLY -- it does not fire for French (Latin script), so French input would
silently skip stage-1a translation and get keyword-matched as raw French
text against English-only KNOWN_OBJECTS/COLORS/MATERIALS/PATTERNS lists.
needs_translation() itself was NOT modified (it is part of the system that
produced every existing EN/FA result). Instead a new, additive
--force-translation flag was added to refine.py and run_baseline.py that
bypasses the needs_translation() gate without changing what it means for
any other input. Regression-verified before this sweep ran: one EN item
and one FA item re-run WITHOUT the flag reproduced their original mesh.obj
SHA256 and translation output byte-for-byte (see report.json
"regression_check"). --force-translation is applied UNIFORMLY to all 20
French items (never conditionally per-item), since script-based detection
would fire on only some of these prompts.

    envs/eval_metrics/bin/python scripts/eval/french_control_sweep.py
"""

import csv
import datetime as _dt
import json
import os
import re
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "eval"))
sys.path.insert(0, os.path.join(ROOT, "pipeline", "verifier"))
import final_ablation_sweep as S               # noqa: E402
from compute_metrics import load_clip, clip_scores  # noqa: E402

sys.path.insert(0, "/tmp/claude-1000/-home-human/75db5a49-fb6a-4d96-ba69-164ab1a5a284/scratchpad")
from fr_verification_data import ROWS as VERIF_ROWS  # noqa: E402

RUN_BASELINE = os.path.join(ROOT, "scripts", "run_baseline.py")
BASELINE_DIR = os.path.join(ROOT, "results", "baseline")
OUT_ROOT = os.path.join(ROOT, "results", "eval", "french_control_sweep")
MLLM_PY = os.path.join(ROOT, "envs", "mllm", "bin", "python")

FR_PROMPTS = [r["fr"] for r in VERIF_ROWS]
assert len(FR_PROMPTS) == 20

PRECOMMIT = (
    "Whatever French returns will be reported as-is. If French shows the same "
    "failure rate as Persian, the claim that the gap is resource-driven is "
    "withdrawn and the gap is reported as affecting non-English input "
    "generally. If French is clean, the claim stands. No second language "
    "will be tried after seeing this result."
)


def _commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                       text=True).strip()
    except Exception:
        return None


def write_verification_table(out_dir):
    path = os.path.join(out_dir, "fr_source_verification.csv")
    cols = ["item", "en", "fr", "obj", "colour", "material", "pattern",
           "modifiers", "present", "note"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in VERIF_ROWS:
            w.writerow(r)
    return path


def load_state(runs_tsv):
    state = {}
    if os.path.isfile(runs_tsv):
        for ln in open(runs_tsv, encoding="utf-8"):
            p = ln.rstrip("\n").split("\t")
            if len(p) >= 4:
                state[int(p[0])] = {"run_dir": p[1], "status": p[2], "wall_s": p[3]}
    return state


def append_state(runs_tsv, item, run_dir, status, wall_s):
    with open(runs_tsv, "a", encoding="utf-8") as f:
        f.write(f"{item}\t{run_dir}\t{status}\t{wall_s}\n")


def run_dir_complete(basename):
    d = os.path.join(BASELINE_DIR, basename)
    lp = os.path.join(d, "log.txt")
    if not os.path.isfile(lp) or not os.path.isfile(os.path.join(d, "mesh.obj")):
        return False
    txt = open(lp, encoding="utf-8", errors="replace").read()
    return "\nFINAL:" in txt or txt.startswith("FINAL:")


def do_run(prompt, log_path):
    before = set(os.listdir(BASELINE_DIR)) if os.path.isdir(BASELINE_DIR) else set()
    cmd = (["python3", RUN_BASELINE, "--prompt", prompt] + S.BASE_FLAGS
           + S.CONDITIONS[4] + ["--force-translation"])
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8") as lf:
        lf.write("CMD: " + " ".join(cmd) + "\n\n")
        lf.flush()
        rc = subprocess.run(cmd, cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT,
                            text=True).returncode
    dt = time.time() - t0
    after = set(os.listdir(BASELINE_DIR)) if os.path.isdir(BASELINE_DIR) else set()
    new = sorted(after - before)
    return rc, (new[-1] if new else None), dt


_FINAL_RE = re.compile(r"^FINAL:\s*(.+)$", re.M)
_ITERS_RE = re.compile(r"iterations run\s*:\s*(\d+)\s+of max")


def parse_run(basename):
    d = os.path.join(BASELINE_DIR, basename)
    log = open(os.path.join(d, "log.txt"), encoding="utf-8", errors="replace").read()
    m = _FINAL_RE.search(log)
    ft = m.group(1).strip().lower() if m else ""
    final = "accept" if "accepted" in ft else "reject" if "reject" in ft else "?"
    m = _ITERS_RE.search(log)
    iters_used = int(m.group(1)) if m else None

    tr = ""
    for cand in (os.path.join(d, "iter0", "prompt_translation.txt"),
                os.path.join(d, "prompt_translation.txt")):
        if os.path.isfile(cand):
            tr = open(cand, encoding="utf-8").read().strip()
            break

    vj_path = os.path.join(d, "verify.json")
    vj = json.load(open(vj_path, encoding="utf-8")) if os.path.isfile(vj_path) else {}

    return dict(
        run_dir=basename, final=final, iters_used=iters_used,
        stage1_translation=tr,
        identity_status=vj.get("identity_status", ""),
        matched_object=vj.get("object"),
        attributes=vj.get("attributes", []),
        accept=vj.get("accept"),
        reason=vj.get("reason", ""),
    )


def derive_gt(helper_py):
    """GT object + attribute words per item, via the real verify.py constants
    and parse_object -- run under envs/mllm (score_neutral_renders.py pattern),
    never hand-duplicated."""
    prog = (
        "import json, sys, os\n"
        f"sys.path.insert(0, {os.path.join(ROOT, 'pipeline', 'verifier')!r})\n"
        f"sys.path.insert(0, {os.path.join(ROOT, 'scripts', 'eval')!r})\n"
        "import final_ablation_sweep as S\n"
        "from verify import parse_object, COLORS, MATERIALS, PATTERNS\n"
        "out = {}\n"
        "for i, p in enumerate(S.EN_PROMPTS, 1):\n"
        "    words = [w.strip('.,') for w in p.lower().split()]\n"
        "    gt = {'object': parse_object(p)}\n"
        "    for cat, S_ in (('color', COLORS), ('material', MATERIALS), ('pattern', PATTERNS)):\n"
        "        hit = [w for w in words if w in S_]\n"
        "        gt[cat] = hit[0] if hit else None\n"
        "    out[i] = gt\n"
        "print(json.dumps(out))\n"
    )
    r = subprocess.run([helper_py, "-c", prog], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"[french_control_sweep] GT helper failed: {r.stderr}")
    return {int(k): v for k, v in json.loads(r.stdout).items()}


# Same-category synonym pairs that verify.py's MATERIALS/COLORS sets list as
# SEPARATE keyword entries but which name the same value -- e.g. "wooden" (the
# word used in every EN_PROMPTS item) vs "wood" (a common stage-1 translation
# rendering of "en bois"). Comparing raw strings would flag this as a value
# substitution when it is not; canonicalise before comparing.
_SYNONYMS = {"wood": "wooden", "grey": "gray", "golden": "gold",
            "aluminum": "aluminium", "violet": "purple", "tan": "beige"}


def _canon(word):
    return _SYNONYMS.get(word, word) if word else word


def classify(item, gt, run):
    final = run["final"]
    identity_status = run["identity_status"]
    matched_object = run["matched_object"]
    obj_match = (matched_object == gt["object"])
    triggered = {a["kind"]: (a["attr"], a["passed"]) for a in run["attributes"]}

    gt_cats = {c: gt[c] for c in ("color", "material", "pattern") if gt[c]}
    dropped, drifted, correct = [], [], []
    for cat, word in gt_cats.items():
        if cat not in triggered:
            dropped.append(cat)
        elif _canon(triggered[cat][0]) != _canon(word):
            drifted.append((cat, word, triggered[cat][0], triggered[cat][1]))
        else:
            correct.append((cat, word, triggered[cat][1]))

    if final == "accept":
        if not obj_match:
            cls = "spurious_accept"
        elif drifted and any(passed for _, _, _, passed in drifted):
            cls = "spurious_accept"
        elif dropped:
            cls = "coverage_gap_accept"
        else:
            cls = "genuine_accept"
    elif final == "reject":
        if identity_status == "unknown":
            cls = "correctly_rejected"          # pending Task-27B-style split
        else:
            cls = "rejected_on_real_signal"
    else:
        cls = "UNPARSED"

    return dict(item=item, gt_object=gt["object"], matched_object=matched_object,
               obj_match=obj_match, final=final, identity_status=identity_status,
               dropped_categories=dropped, drifted_categories=drifted,
               correct_categories=[c for c, _, _ in correct],
               classification=cls, proxy=run["stage1_translation"],
               run_dir=run["run_dir"])


def run_regression_check():
    """Confirm --force-translation changes nothing when absent: one EN item,
    one FA item, re-run without the flag, compared to their pre-existing
    on-disk results by mesh SHA256 (+ translation text for FA)."""
    import hashlib

    def sha(p):
        return hashlib.sha256(open(p, "rb").read()).hexdigest()

    checks = {}

    en_orig = os.path.join(BASELINE_DIR, "20260831-100144-triposr-a-round-black-metal-wall-clock")
    log_path = os.path.join("/tmp", "task35_regress_en.log")
    rc, rd, dt = _run_plain("a round black metal wall clock", log_path)
    en_new = os.path.join(BASELINE_DIR, rd) if rd else None
    checks["EN_item1_no_flag"] = dict(
        original_dir=os.path.relpath(en_orig, ROOT),
        new_dir=os.path.relpath(en_new, ROOT) if en_new else None,
        mesh_sha_original=sha(os.path.join(en_orig, "mesh.obj")),
        mesh_sha_new=sha(os.path.join(en_new, "mesh.obj")) if en_new else None,
        translation_file_written=os.path.isfile(
            os.path.join(en_new, "iter0", "prompt_translation.txt")) if en_new else None,
        wall_s=round(dt, 1),
    )
    checks["EN_item1_no_flag"]["identical"] = (
        checks["EN_item1_no_flag"]["mesh_sha_original"] == checks["EN_item1_no_flag"]["mesh_sha_new"]
        and checks["EN_item1_no_flag"]["translation_file_written"] is False)

    fa_orig = os.path.join(BASELINE_DIR, "20260831-215552-triposr-prompt")
    log_path = os.path.join("/tmp", "task35_regress_fa.log")
    rc, rd, dt = _run_plain("یک ساعت دیواری گرد فلزی مشکی", log_path)
    fa_new = os.path.join(BASELINE_DIR, rd) if rd else None
    orig_tr = open(os.path.join(fa_orig, "iter0", "prompt_translation.txt")).read().strip()
    new_tr = (open(os.path.join(fa_new, "iter0", "prompt_translation.txt")).read().strip()
             if fa_new and os.path.isfile(os.path.join(fa_new, "iter0", "prompt_translation.txt")) else None)
    checks["FA_item1_no_flag"] = dict(
        original_dir=os.path.relpath(fa_orig, ROOT),
        new_dir=os.path.relpath(fa_new, ROOT) if fa_new else None,
        mesh_sha_original=sha(os.path.join(fa_orig, "mesh.obj")),
        mesh_sha_new=sha(os.path.join(fa_new, "mesh.obj")) if fa_new else None,
        translation_original=orig_tr, translation_new=new_tr,
        wall_s=round(dt, 1),
    )
    checks["FA_item1_no_flag"]["identical"] = (
        checks["FA_item1_no_flag"]["mesh_sha_original"] == checks["FA_item1_no_flag"]["mesh_sha_new"]
        and orig_tr == new_tr)
    return checks


def _run_plain(prompt, log_path):
    before = set(os.listdir(BASELINE_DIR))
    cmd = (["python3", RUN_BASELINE, "--prompt", prompt] + S.BASE_FLAGS + S.CONDITIONS[4])
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8") as lf:
        rc = subprocess.run(cmd, cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT,
                            text=True).returncode
    dt = time.time() - t0
    after = set(os.listdir(BASELINE_DIR))
    new = sorted(after - before)
    return rc, (new[-1] if new else None), dt


def main():
    prior = sorted(d for d in os.listdir(OUT_ROOT)
                   if os.path.isdir(os.path.join(OUT_ROOT, d))) if os.path.isdir(OUT_ROOT) else []
    out_dir = None
    for d in reversed(prior):
        rt = os.path.join(OUT_ROOT, d, "runs.tsv")
        meta_done = os.path.isfile(os.path.join(OUT_ROOT, d, "meta.json"))
        if os.path.isfile(rt) and not meta_done:
            # resume this dir whether the 20 pipeline runs are still in
            # progress or already done but classification/CLIP-scoring
            # (post-processing) hasn't finished yet -- meta.json is the only
            # true completion marker.
            out_dir = os.path.join(OUT_ROOT, d)
            break
        if meta_done:
            break
    if out_dir is None:
        out_dir = os.path.join(OUT_ROOT, _dt.datetime.now().strftime("%Y%m%d-%H%M%S"))
    log_dir = os.path.join(out_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    runs_tsv = os.path.join(out_dir, "runs.tsv")

    precommit_path = os.path.join(out_dir, "precommit.json")
    if not os.path.isfile(precommit_path):
        json.dump(dict(task="TASK 35 -- third language control (G3): French",
                       precommitment=PRECOMMIT,
                       written_before_any_run=_dt.datetime.now().isoformat(timespec="seconds"),
                       commit=_commit()), open(precommit_path, "w"), indent=2)
        print(f"[french_control_sweep] pre-commitment written to {precommit_path}")

    verif_path = write_verification_table(out_dir)
    print(f"[french_control_sweep] fr_source_verification.csv written to {verif_path} "
          f"(before any run)")

    regression_path = os.path.join(out_dir, "regression_check.json")
    if os.path.isfile(regression_path):
        regression = json.load(open(regression_path))
        print(f"[french_control_sweep] regression check already recorded at {regression_path}")
    else:
        print("[french_control_sweep] running EN/FA no-flag regression check ...")
        regression = run_regression_check()
        json.dump(regression, open(regression_path, "w"), indent=2)
    for k, v in regression.items():
        print(f"  {k}: identical={v['identical']}")
    if not all(v["identical"] for v in regression.values()):
        print("[french_control_sweep] REGRESSION CHECK FAILED -- stopping before the French sweep.")
        return

    state = load_state(runs_tsv)
    for item in range(1, 21):
        if item in state and state[item]["status"] == "done" and run_dir_complete(state[item]["run_dir"]):
            print(f"  item {item:2}: skip (done)")
            continue
        prompt = FR_PROMPTS[item - 1]
        print(f"  item {item:2}: running ...  {prompt!r}", flush=True)
        rc, rd, dt = do_run(prompt, os.path.join(log_dir, f"fr{item:02d}.log"))
        if rd is None:
            status = "error-no-dir"
        elif rc != 0:
            status = f"error-rc{rc}"
        elif not run_dir_complete(rd):
            status = "incomplete"
        else:
            status = "done"
        append_state(runs_tsv, item, rd or "-", status, round(dt, 1))
        state[item] = {"run_dir": rd or "-", "status": status, "wall_s": round(dt, 1)}
        print(f"    -> {status}  {rd}  ({dt:.0f}s)")

    failures = {i: v for i, v in state.items() if v["status"] != "done"}
    if failures:
        print(f"\n[french_control_sweep] FAILURES: {failures}")
        return

    # ---- parse + classify ----
    gt = derive_gt(MLLM_PY)
    rows = []
    for item in range(1, 21):
        run = parse_run(state[item]["run_dir"])
        cls = classify(item, gt[item], run)
        cls["prompt_fr"] = FR_PROMPTS[item - 1]
        cls["prompt_en"] = S.EN_PROMPTS[item - 1]
        cls["iters_used"] = run["iters_used"]
        cls["reason"] = run["reason"]
        rows.append(cls)

    with open(os.path.join(out_dir, "classification.csv"), "w", newline="",
              encoding="utf-8") as f:
        cols = ["item", "prompt_en", "prompt_fr", "gt_object", "matched_object",
               "obj_match", "final", "identity_status", "dropped_categories",
               "drifted_categories", "correct_categories", "classification",
               "iters_used", "proxy", "reason", "run_dir"]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            rr = dict(r)
            rr["dropped_categories"] = ";".join(rr["dropped_categories"])
            rr["drifted_categories"] = str(rr["drifted_categories"])
            rr["correct_categories"] = ";".join(rr["correct_categories"])
            w.writerow(rr)

    # ---- CLIP intent scoring ----
    device = "cuda"
    model, proc = load_clip(device)
    clip_intents = {}
    for item in range(1, 21):
        rd = os.path.join(BASELINE_DIR, state[item]["run_dir"], "renders")
        from PIL import Image
        vps = sorted(os.path.join(rd, f) for f in os.listdir(rd)
                     if f.lower().endswith(".png"))[:6]
        views = [Image.open(p).convert("RGB") for p in vps]
        ci = clip_scores(model, proc, views, [S.EN_PROMPTS[item - 1]], device)[0]
        clip_intents[item] = round(ci, 6)

    with open(os.path.join(out_dir, "clip_intent.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item", "clip_intent"])
        for item in range(1, 21):
            w.writerow([item, clip_intents[item]])

    counts = {}
    for r in rows:
        counts[r["classification"]] = counts.get(r["classification"], 0) + 1
    unknown_items = [r["item"] for r in rows if r["identity_status"] == "unknown"]
    ros_items = [r["item"] for r in rows if r["classification"] == "rejected_on_real_signal"]

    meta = dict(
        task="TASK 35 -- third language control (G3): French",
        precommitment=PRECOMMIT,
        generated=_dt.datetime.now().isoformat(timespec="seconds"),
        commit=_commit(),
        regression_check=regression,
        source_note=("French prompts hand-translated by the coding assistant (Claude), "
                     "not an independent human or model; not the pipeline's stage-1 "
                     "model (Qwen3-1.7B) so the self-translation circularity does not "
                     "apply, but this is still machine translation without human "
                     "verification -- the experiment's main validity threat. See "
                     "fr_source_verification.csv."),
        code_change_note=("needs_translation() (Persian-script only) was NOT modified. "
                          "A new --force-translation flag on refine.py/run_baseline.py "
                          "bypasses it uniformly for all 20 French items. Regression "
                          "confirmed byte-identical EN/FA behaviour when the flag is "
                          "absent (see regression_check above)."),
        limitation_note=("needs_translation() is Persian-specific by design; the French "
                         "arm required an explicit --force-translation override. This is "
                         "a scoping property of the implementation, not a finding about "
                         "French."),
        classification_counts=counts,
        identity_unknown_items=unknown_items, identity_unknown_count=len(unknown_items),
        rejected_on_real_signal_items=ros_items, rejected_on_real_signal_count=len(ros_items),
        clip_intent_mean_FR=round(sum(clip_intents.values()) / 20, 6),
    )
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\n[french_control_sweep] wrote {out_dir}/"
          f"{{classification.csv,clip_intent.csv,meta.json,fr_source_verification.csv}}")
    print("classification counts:", counts)
    print("identity_status==unknown:", unknown_items)
    print("rejected_on_real_signal:", ros_items)
    print("clip_intent mean (FR):", meta["clip_intent_mean_FR"])


if __name__ == "__main__":
    main()

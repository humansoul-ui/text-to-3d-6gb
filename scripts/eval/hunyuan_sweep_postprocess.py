"""Task 21 Steps 2-4: neutral renders (both backbones) + diagnostics TSV +
comparison sheets, over the 20 EN held-out items.

Re-runnable / resumable:
  * a per-item render dir with 6 view_XX.png is skipped
  * diagnostics.tsv and the sheets are rewritten every run (cheap)

NO scoring. NO pipeline change. render_mesh_views.py normalisation is used
EXACTLY as shipped (max half-extent -> 0.5); .obj transform [2,1,0],
.glb transform [2,0,1].

  envs/triposr/bin/python scripts/eval/hunyuan_sweep_postprocess.py \
      --hunyuan-dir results/eval/hunyuan_benchmark/<ts> \
      --out-dir     results/week7_hunyuan_sweep
"""

import argparse
import csv
import os
import subprocess
import sys

import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "scripts", "eval"))
import final_ablation_sweep as S  # noqa: E402

SWEEP_RUNS_TSV = os.path.join(
    PROJECT_ROOT, "results", "eval", "final_ablation_sweep", "20260831-095548", "runs.tsv"
)
BASELINE_DIR = os.path.join(PROJECT_ROOT, "results", "baseline")
RENDER = os.path.join(PROJECT_ROOT, "pipeline", "render", "render_mesh_views.py")
TRIPOSR_PY = os.path.join(PROJECT_ROOT, "envs", "triposr", "bin", "python")
SHEET_DIR = os.path.join(PROJECT_ROOT, "results", "week7_render_validation")
NVIEWS, RES = 6, 256


def en_cond3_run_ids():
    out = {}
    with open(SWEEP_RUNS_TSV, encoding="utf-8") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 4 and p[0] == "en" and p[2] == "3":
                out[int(p[1])] = p[3]
    return out


def have_6(d):
    return all(os.path.isfile(os.path.join(d, f"view_{i:02d}.png")) for i in range(NVIEWS))


def render(mesh_path, out_dir):
    if have_6(out_dir):
        return True, "cached"
    os.makedirs(out_dir, exist_ok=True)
    r = subprocess.run(
        [TRIPOSR_PY, RENDER, "--mesh", mesh_path, "--output-dir", out_dir,
         "--n-views", str(NVIEWS), "--resolution", str(RES)],
        capture_output=True, text=True, cwd=PROJECT_ROOT,
    )
    ok = r.returncode == 0 and have_6(out_dir)
    if not ok:
        with open(os.path.join(out_dir, "render_error.txt"), "w") as f:
            f.write(r.stdout + "\n--- stderr ---\n" + r.stderr)
    return ok, ("ok" if ok else f"rc={r.returncode}")


def coverage(render_dir):
    """per-view + mean fraction of non-pure-white pixels."""
    vals = []
    for i in range(NVIEWS):
        p = os.path.join(render_dir, f"view_{i:02d}.png")
        if not os.path.isfile(p):
            vals.append(float("nan"))
            continue
        a = np.asarray(Image.open(p).convert("RGB"))
        nonbg = np.any(a != 255, axis=-1).mean()
        vals.append(round(float(nonbg), 5))
    finite = [v for v in vals if v == v]
    mean = round(sum(finite) / len(finite), 5) if finite else float("nan")
    return mean, vals


def mesh_diag(mesh_path):
    m = trimesh.load(mesh_path, force="mesh", process=False)
    v = np.asarray(m.vertices, dtype=float)
    lo, hi = v.min(0), v.max(0)
    ext = hi - lo
    max_half = float(ext.max() / 2.0)
    try:
        wt = bool(m.is_watertight)
    except Exception:
        wt = None
    try:
        euler = int(m.euler_number)
    except Exception:
        euler = None
    try:
        ncomp = len(m.split(only_watertight=False))
    except Exception:
        ncomp = None
    return {
        "verts": len(m.vertices), "faces": len(m.faces),
        "ext_x": round(float(ext[0]), 5), "ext_y": round(float(ext[1]), 5),
        "ext_z": round(float(ext[2]), 5), "max_half_extent": round(max_half, 5),
        "watertight": wt, "euler_number": euler, "n_components": ncomp,
    }


FONT_PATHS = ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf")


def _font(sz):
    for p in FONT_PATHS:
        if os.path.exists(p):
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def sheet(item, prompt, tri_dir, hun_dir, hun_ok, out_png):
    CELL, PAD, LBL, HEAD = 256, 10, 26, 40
    W = PAD * 3 + CELL * 2
    H = HEAD + NVIEWS * (LBL + CELL + PAD) + PAD
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)
    d.text((PAD, 8), f"item {item}  {prompt!r}", fill="black", font=_font(15))
    sub = "col 1 = TripoSR neutral   |   col 2 = Hunyuan3D-2mini neutral"
    if not hun_ok:
        sub += "   [HUNYUAN MISSING/FAILED]"
    d.text((PAD, HEAD - 12), sub, fill=(90, 90, 90), font=_font(14))
    y = HEAD + 6
    for i in range(NVIEWS):
        d.text((PAD, y), f"view_{i:02d}", fill="black", font=_font(15))
        yi = y + LBL
        for c, base in enumerate((tri_dir, hun_dir)):
            x = PAD + c * (CELL + PAD)
            fp = os.path.join(base, f"view_{i:02d}.png")
            if os.path.isfile(fp):
                im.paste(Image.open(fp).convert("RGB").resize((CELL, CELL)), (x, yi))
            else:
                d.rectangle([x, yi, x + CELL, yi + CELL], outline=(200, 0, 0))
                d.text((x + 8, yi + 8), "missing", fill=(200, 0, 0), font=_font(13))
        y = yi + CELL + PAD
    im.save(out_png)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hunyuan-dir", required=True,
                    help="hunyuan_benchmark.py --out-dir (has item<NN>/mesh.glb + runs.tsv)")
    ap.add_argument("--out-dir", default=os.path.join(PROJECT_ROOT, "results", "week7_hunyuan_sweep"))
    ap.add_argument("--items", default=",".join(str(i) for i in range(1, 21)))
    args = ap.parse_args()

    items = [int(x) for x in args.items.split(",") if x.strip()]
    out_dir = os.path.abspath(args.out_dir)
    tri_root = os.path.join(out_dir, "renders_triposr")
    hun_root = os.path.join(out_dir, "renders_hunyuan")
    os.makedirs(tri_root, exist_ok=True)
    os.makedirs(hun_root, exist_ok=True)
    os.makedirs(SHEET_DIR, exist_ok=True)

    run_ids = en_cond3_run_ids()
    hun_dir = os.path.abspath(args.hunyuan_dir)

    rows = []
    render_fail = []
    for it in items:
        prompt = S.EN_PROMPTS[it - 1]
        run_id = run_ids[it]
        obj = os.path.join(BASELINE_DIR, run_id, "mesh.obj")
        glb = os.path.join(hun_dir, f"item{it:02d}", "mesh.glb")
        tri_d = os.path.join(tri_root, f"item{it:02d}")
        hun_d = os.path.join(hun_root, f"item{it:02d}")

        print(f"\n=== item {it:02d}  {prompt}")
        # ---- TripoSR render
        ok_t, why_t = render(obj, tri_d)
        print(f"  triposr render: {why_t}")
        if not ok_t:
            render_fail.append((it, "triposr", why_t))
        # ---- Hunyuan render
        ok_h = os.path.isfile(glb)
        why_h = "no glb (benchmark fail/missing)"
        if ok_h:
            ok_h, why_h = render(glb, hun_d)
        print(f"  hunyuan render: {why_h}")
        if os.path.isfile(glb) and not ok_h:
            render_fail.append((it, "hunyuan", why_h))

        # ---- diagnostics
        for bk, mp, rd, present in (("triposr", obj, tri_d, True),
                                    ("hunyuan", glb, hun_d, os.path.isfile(glb))):
            row = {"item": it, "prompt": prompt, "backbone": bk,
                   "run_id_source": run_id if bk == "triposr" else os.path.basename(hun_dir)}
            if present:
                try:
                    row.update(mesh_diag(mp))
                except Exception as e:
                    row["mesh_diag_error"] = repr(e)
                cm, cv = coverage(rd)
                row["frame_coverage_mean"] = cm
                for i, v in enumerate(cv):
                    row[f"cov_v{i}"] = v
            else:
                row["mesh_diag_error"] = "mesh missing"
            rows.append(row)

        # ---- sheet
        sheet(it, prompt, tri_d, hun_d, os.path.isfile(glb) and have_6(hun_d),
              os.path.join(SHEET_DIR, f"compare_hunyuan_sweep_item{it:02d}.png"))

    # ---- write TSV
    cols = ["item", "prompt", "backbone", "run_id_source", "verts", "faces",
            "ext_x", "ext_y", "ext_z", "max_half_extent", "watertight",
            "euler_number", "n_components", "frame_coverage_mean",
            "cov_v0", "cov_v1", "cov_v2", "cov_v3", "cov_v4", "cov_v5",
            "mesh_diag_error"]
    tsv_path = os.path.join(out_dir, "diagnostics.tsv")
    with open(tsv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)

    print(f"\ndiagnostics -> {tsv_path}")
    print(f"sheets      -> {SHEET_DIR}/compare_hunyuan_sweep_item*.png")
    if render_fail:
        print("RENDER FAILURES:")
        for it, bk, why in render_fail:
            print(f"  item{it:02d} {bk}: {why}")
    else:
        print("no render failures.")


if __name__ == "__main__":
    main()

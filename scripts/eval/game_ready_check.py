"""TASK 36 Part G -- "game-ready" claim check (thesis 6.2).

READ-ONLY. Loads the 20 TripoSR EN cond-3 meshes (from the held-out sweep
results/eval/final_ablation_sweep/20260831-095548/) and the 20 successful
Hunyuan3D-2mini meshes (results/eval/hunyuan_benchmark/20260901-234659/) via
trimesh and checks: UV coordinates, a texture image, real (non-uniform)
per-vertex colour, face count, zero-area faces, and duplicate vertices.
Watertight/manifold status is NOT recomputed here -- Task 31 Part C's numbers
(results/eval/structural_geometry_metrics/20260911-150303/) are cited as-is
in the thesis-appendix writeup; `is_watertight` is still recorded per-mesh
below only as a local cross-check field, not a replacement figure.

    envs/triposr/bin/python scripts/eval/game_ready_check.py
"""

import csv
import json
import os

import numpy as np
import trimesh

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SWEEP_SUMMARY = os.path.join(ROOT, "results", "eval", "final_ablation_sweep",
                             "20260831-095548", "summary.csv")
HUNYUAN_RUNS = os.path.join(ROOT, "results", "eval", "hunyuan_benchmark",
                            "20260901-234659", "runs.tsv")
BASELINE_DIR = os.path.join(ROOT, "results", "baseline")
OUT_PATH = os.path.join(ROOT, "results", "eval", "thesis_appendix",
                        "20260912-123539", "game_ready_check.json")


def inspect(path):
    out = dict(path=path, load_ok=False)
    try:
        m = trimesh.load(path, force="mesh", process=False)
        out["load_ok"] = True
    except Exception as e:
        out["load_error"] = str(e)
        return out

    out["n_vertices"] = int(len(m.vertices))
    out["n_faces"] = int(len(m.faces))
    out["has_uv"] = bool(hasattr(m.visual, "uv") and m.visual.uv is not None
                         and len(getattr(m.visual, "uv", [])) > 0)
    try:
        tex = getattr(m.visual, "material", None)
        has_tex_image = bool(tex is not None and getattr(tex, "image", None) is not None)
    except Exception:
        has_tex_image = False
    out["has_texture_image"] = has_tex_image

    has_vertex_colors = False
    try:
        vc = m.visual.vertex_colors
        # trimesh fabricates a default uniform-grey vertex_colors array even
        # with no real per-vertex colour data; only count it as real if it
        # is not uniform across every vertex.
        has_vertex_colors = bool(vc is not None and len(vc) > 0 and not np.all(vc == vc[0]))
    except Exception:
        pass
    out["has_real_vertex_colors"] = has_vertex_colors

    try:
        areas = m.area_faces
        out["n_zero_area_faces"] = int(np.sum(areas < 1e-12))
    except Exception as e:
        out["n_zero_area_faces"] = f"ERROR: {e}"
    try:
        uniq = np.unique(m.vertices.round(decimals=8), axis=0)
        out["n_duplicate_vertices"] = int(len(m.vertices) - len(uniq))
    except Exception as e:
        out["n_duplicate_vertices"] = f"ERROR: {e}"
    try:
        out["is_watertight"] = bool(m.is_watertight)
    except Exception:
        out["is_watertight"] = None
    return out


def main():
    rows = list(csv.DictReader(open(SWEEP_SUMMARY)))
    c3 = {int(r["item"]): r["run_dir"] for r in rows if r["lang"] == "en" and r["cond"] == "3"}
    assert len(c3) == 20

    hy_rows = list(csv.DictReader(open(HUNYUAN_RUNS), delimiter="\t"))
    hy = {int(r["item"]): r["glb_path"] for r in hy_rows if r["status"] == "ok"}
    assert len(hy) == 20

    results = {"triposr": {}, "hunyuan": {}}
    for item, rd in sorted(c3.items()):
        results["triposr"][item] = inspect(os.path.join(BASELINE_DIR, rd, "mesh.obj"))
    for item, path in sorted(hy.items()):
        results["hunyuan"][item] = inspect(path)

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(results, f, indent=2)

    for bk in ("triposr", "hunyuan"):
        print(f"=== {bk} ===")
        n_load_ok = sum(1 for v in results[bk].values() if v["load_ok"])
        n_uv = sum(1 for v in results[bk].values() if v.get("has_uv"))
        n_tex = sum(1 for v in results[bk].values() if v.get("has_texture_image"))
        n_vc = sum(1 for v in results[bk].values() if v.get("has_real_vertex_colors"))
        faces = [v["n_faces"] for v in results[bk].values() if v["load_ok"]]
        zero_area_total = sum(v["n_zero_area_faces"] for v in results[bk].values()
                              if isinstance(v.get("n_zero_area_faces"), int))
        dup_vert_total = sum(v["n_duplicate_vertices"] for v in results[bk].values()
                             if isinstance(v.get("n_duplicate_vertices"), int))
        print(f"  load_ok: {n_load_ok}/20")
        print(f"  has_uv: {n_uv}/20  has_texture_image: {n_tex}/20  "
              f"has_real_vertex_colors: {n_vc}/20")
        print(f"  faces: min={min(faces)} max={max(faces)} mean={sum(faces)/len(faces):.0f}")
        print(f"  total zero-area faces across 20: {zero_area_total}")
        print(f"  total duplicate-vertex count across 20: {dup_vert_total}")
        n_zero = sum(1 for v in results[bk].values()
                    if isinstance(v.get("n_zero_area_faces"), int) and v["n_zero_area_faces"] > 0)
        n_dup = sum(1 for v in results[bk].values()
                   if isinstance(v.get("n_duplicate_vertices"), int) and v["n_duplicate_vertices"] > 0)
        print(f"  items with >=1 zero-area face: {n_zero}/20")
        print(f"  items with >=1 duplicate vertex: {n_dup}/20")
        print()

    print(f"[game_ready_check] wrote {OUT_PATH}")


if __name__ == "__main__":
    main()

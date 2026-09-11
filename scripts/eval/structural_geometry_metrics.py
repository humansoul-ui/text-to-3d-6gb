"""Task 31 Part C -- structural geometry metrics, TripoSR vs Hunyuan3D-2mini
(supervisor items F3, F4). Read-only: no GPU, no pipeline change, no re-run.

FRAMING CONSTRAINT (stated here and in every output file, per the task):
every metric below is a STRUCTURAL SANITY check (watertightness, component
count, winding consistency, Euler characteristic, volume computability) --
NOT a quality metric, and NOT a substitute for the reference-based metrics
(Chamfer distance, F-score) that are impossible here because no ground-truth
mesh exists for these prompts. A mesh can score perfectly on every metric in
this file and still be a bad mesh: item 13's Hunyuan output (a solid,
near-cubic block with no resemblance to "a round marble table") is
WATERTIGHT, single-component, winding-consistent, and euler_number=2 --
structurally perfect, and geometrically wrong. None of the numbers below
should be read as "backbone X makes better meshes than backbone Y."

Reuses, unmodified:
  - results/week7_hunyuan_sweep/diagnostics.tsv (Task 21's per-item/backbone
    verts, faces, watertight, euler_number, n_components -- already computed,
    never reported as a proper comparison until now)
  - scripts/eval/paired_stats.py's _paired_row / sign_test / wilcoxon_signed_rank
    (sign_test on paired binary watertight outcomes IS the McNemar exact test:
    same discordant-pairs exact binomial construction)

Adds (computed fresh from the mesh files on disk, NOT in diagnostics.tsv):
  is_winding_consistent, is_volume, volume sign -- all cheap, purely
  topological/algebraic trimesh properties (no BVH / broad-phase needed).
  SKIPPED: a self-intersecting-face count. trimesh's collision/boolean path
  needs the optional `rtree` and `python-fcl` packages; neither is installed
  in envs/triposr (checked: ImportError for both), and installing new
  dependencies for a read-only audit task is out of scope here. Recorded as
  skipped, not silently omitted.

    envs/triposr/bin/python scripts/eval/structural_geometry_metrics.py
"""

import csv
import datetime as _dt
import json
import os
import statistics as st
import subprocess
import sys
from collections import Counter

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "eval"))

DIAG = os.path.join(ROOT, "results", "week7_hunyuan_sweep", "diagnostics.tsv")
HUNYUAN_RUN = "20260901-234659"
OUT_ROOT = os.path.join(ROOT, "results", "eval", "structural_geometry_metrics")


def _commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return None


def _bool(s):
    return s.strip() == "True"


def load_diag():
    rows = list(csv.DictReader(open(DIAG), delimiter="\t"))
    tr = {int(r["item"]): r for r in rows if r["backbone"] == "triposr"}
    hy = {int(r["item"]): r for r in rows if r["backbone"] == "hunyuan"}
    assert sorted(tr) == sorted(hy) == list(range(1, 21))
    return tr, hy


def per_backbone_summary(rows_by_item, name):
    items = sorted(rows_by_item)
    watertight = [_bool(rows_by_item[i]["watertight"]) for i in items]
    faces = [int(rows_by_item[i]["faces"]) for i in items]
    verts = [int(rows_by_item[i]["verts"]) for i in items]
    n_comp = [int(rows_by_item[i]["n_components"]) for i in items]
    euler = [int(rows_by_item[i]["euler_number"]) for i in items]
    return dict(
        backbone=name, n=len(items),
        watertight_count=sum(watertight), watertight_frac=round(sum(watertight) / len(items), 4),
        faces_mean=round(st.mean(faces), 1), faces_median=st.median(faces),
        verts_mean=round(st.mean(verts), 1), verts_median=st.median(verts),
        n_components_mean=round(st.mean(n_comp), 3), n_components_median=st.median(n_comp),
        euler_number_distribution=dict(sorted(Counter(euler).items())),
    )


def mesh_path_triposr(row):
    return os.path.join(ROOT, "results", "baseline", row["run_id_source"], "mesh.obj")


def mesh_path_hunyuan(item):
    return os.path.join(ROOT, "results", "eval", "hunyuan_benchmark", HUNYUAN_RUN,
                        f"item{item:02d}", "mesh.glb")


def fresh_reference_free_metrics(tr, hy):
    import trimesh
    have_rtree = have_fcl = False
    try:
        import rtree  # noqa: F401
        have_rtree = True
    except Exception:
        pass
    try:
        import fcl  # noqa: F401
        have_fcl = True
    except Exception:
        pass
    skip_note = (
        f"self-intersecting-face count SKIPPED for all meshes: trimesh's collision/"
        f"boolean-based self-intersection path requires the optional `rtree` "
        f"(installed={have_rtree}) and `python-fcl` (installed={have_fcl}) packages; "
        f"neither is present in envs/triposr, and installing new dependencies is out "
        f"of scope for this read-only audit."
    )
    print(f"[NOTE] {skip_note}")

    rows = []
    for item in range(1, 21):
        for backbone, path in (("triposr", mesh_path_triposr(tr[item])),
                               ("hunyuan", mesh_path_hunyuan(item))):
            m = trimesh.load(path, force="mesh", process=False)
            vol = float(m.volume)
            rows.append(dict(
                item=item, backbone=backbone,
                is_winding_consistent=bool(m.is_winding_consistent),
                is_volume=bool(m.is_volume),
                volume=round(vol, 6),
                volume_sign="positive" if vol > 0 else ("negative" if vol < 0 else "zero"),
            ))
    return rows, skip_note


def main():
    tr, hy = load_diag()
    items = list(range(1, 21))

    summary_tr = per_backbone_summary(tr, "triposr")
    summary_hy = per_backbone_summary(hy, "hunyuan")

    import paired_stats as PS  # noqa: E402  (unchanged; envs/triposr has numpy but not scipy -- fine, PS is pure numpy)

    # ---- paired: watertight (McNemar exact == sign_test on paired binary outcomes) ----
    wt_tr = [1 if _bool(tr[i]["watertight"]) else 0 for i in items]
    wt_hy = [1 if _bool(hy[i]["watertight"]) else 0 for i in items]
    mcnemar = PS.sign_test(wt_hy, wt_tr)
    b10 = sum(1 for i in items if _bool(hy[i]["watertight"]) and not _bool(tr[i]["watertight"]))
    b01 = sum(1 for i in items if not _bool(hy[i]["watertight"]) and _bool(tr[i]["watertight"]))
    both = sum(1 for i in items if _bool(hy[i]["watertight"]) and _bool(tr[i]["watertight"]))
    neither = sum(1 for i in items if not _bool(hy[i]["watertight"]) and not _bool(tr[i]["watertight"]))
    mcnemar_table = dict(both_watertight=both, hunyuan_only=b10, triposr_only=b01,
                        neither_watertight=neither, n_discordant=mcnemar["n"],
                        p_exact=mcnemar["p_exact"])

    # ---- paired: n_components (Wilcoxon, via the reused _paired_row) ----
    ncomp_row = PS._paired_row("Hunyuan-minus-TripoSR", "n_components", "all20",
                                [int(hy[i]["n_components"]) for i in items],
                                [int(tr[i]["n_components"]) for i in items])

    # ---- paired: face count (Wilcoxon, via the reused _paired_row) ----
    faces_row = PS._paired_row("Hunyuan-minus-TripoSR", "faces", "all20",
                               [int(hy[i]["faces"]) for i in items],
                               [int(tr[i]["faces"]) for i in items])

    fresh_rows, skip_note = fresh_reference_free_metrics(tr, hy)

    ts = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = os.path.join(OUT_ROOT, ts)
    os.makedirs(out_dir, exist_ok=True)

    framing = (
        "STRUCTURAL SANITY METRICS, NOT QUALITY METRICS. A watertight, single-"
        "component, winding-consistent mesh is not necessarily a GOOD mesh -- "
        "item 13's Hunyuan output is a degenerate near-cubic block (see "
        "CLAUDE.md Week-7 section) that is watertight, single-component, "
        "winding-consistent, and euler_number=2: structurally perfect and "
        "geometrically wrong. These numbers say nothing about which backbone "
        "'looks better' -- that question needs reference-based metrics "
        "(Chamfer, F-score), which are impossible here (no ground-truth mesh "
        "exists for these text prompts)."
    )

    result = dict(
        task="Task 31 Part C -- structural geometry metrics (F3, F4)",
        generated=_dt.datetime.now().isoformat(timespec="seconds"),
        commit=_commit(),
        framing_constraint=framing,
        source_diagnostics_tsv=os.path.relpath(DIAG, ROOT),
        per_backbone_summary=dict(triposr=summary_tr, hunyuan=summary_hy),
        paired_watertight_mcnemar_exact=mcnemar_table,
        paired_n_components_wilcoxon=ncomp_row,
        paired_faces_wilcoxon=faces_row,
        fresh_reference_free_metrics_skip_note=skip_note,
        fresh_reference_free_metrics=fresh_rows,
    )
    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(result, f, indent=2)
    with open(os.path.join(out_dir, "fresh_metrics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["item", "backbone", "is_winding_consistent",
                                          "is_volume", "volume", "volume_sign"])
        w.writeheader()
        for r in fresh_rows:
            w.writerow(r)

    print("\n" + "=" * 70)
    print("FRAMING CONSTRAINT: " + framing)
    print("=" * 70)
    print("\n=== per-backbone summary ===")
    for s in (summary_tr, summary_hy):
        print(f"{s['backbone']:10} n={s['n']}  watertight={s['watertight_count']}/{s['n']} "
              f"({s['watertight_frac']:.0%})  faces mean/median={s['faces_mean']}/{s['faces_median']}  "
              f"n_components mean/median={s['n_components_mean']}/{s['n_components_median']}  "
              f"euler_number dist={s['euler_number_distribution']}")
    print("\n=== paired: watertight (McNemar exact) ===")
    print(f"  2x2: both={both} hunyuan_only={b10} triposr_only={b01} neither={neither}")
    print(f"  discordant n={mcnemar['n']}  p_exact={mcnemar['p_exact']:.4f}")
    print("\n=== paired: n_components (Wilcoxon signed-rank) ===")
    print(f"  mean_diff(hunyuan-triposr)={ncomp_row['mean_diff']}  "
          f"n_improve/worsen/tie={ncomp_row['n_improve']}/{ncomp_row['n_worsen']}/{ncomp_row['n_tie']}  "
          f"p_exact={ncomp_row['wilcoxon_p_exact']}")
    print("\n=== paired: face count (Wilcoxon signed-rank) ===")
    print(f"  mean_diff(hunyuan-triposr)={faces_row['mean_diff']}  "
          f"n_improve/worsen/tie={faces_row['n_improve']}/{faces_row['n_worsen']}/{faces_row['n_tie']}  "
          f"p_exact={faces_row['wilcoxon_p_exact']}")
    print(f"\n=== fresh reference-free metrics (skip note: {skip_note}) ===")
    for bk in ("triposr", "hunyuan"):
        sub = [r for r in fresh_rows if r["backbone"] == bk]
        n_wc = sum(1 for r in sub if r["is_winding_consistent"])
        n_iv = sum(1 for r in sub if r["is_volume"])
        signs = Counter(r["volume_sign"] for r in sub)
        print(f"  {bk:10} is_winding_consistent={n_wc}/20  is_volume={n_iv}/20  "
              f"volume_sign={dict(signs)}")
    print(f"\n[structural_geometry_metrics] wrote {out_dir}/{{report.json,fresh_metrics.csv}}")


if __name__ == "__main__":
    main()

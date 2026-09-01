"""Task 15 -- post-hoc correlational read: EN condition-3 CLIP/ImageReward dip
vs already-logged geometry-health stats. READ-ONLY, no GPU, no new scoring, no
pipeline change.

Pulls per-run geometry from `<run_dir>/log.txt` (`[MESH] vertices/faces/volume/
watertight`, `[SPARSE-COND] kept/dropped`), joins with clip_intent /
imagereward_intent from the Task-12 scores.csv, and reports Pearson r + a
paired cond-2 vs cond-3 per-item table. States numbers only.

    python3 scripts/eval/geom_corr_task15.py

Writes results/eval/metrics/20260901-105021/geom_corr_task15.{csv,json}.
"""

import csv
import json
import os
import re
import statistics as st
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "eval"))
import final_ablation_sweep as S  # noqa: E402

SW = os.path.join(ROOT, "results", "eval", "final_ablation_sweep", "20260831-095548")
BASE = os.path.join(ROOT, "results", "baseline")
METRICS = os.path.join(ROOT, "results", "eval", "metrics", "20260901-105021")

_MESH = re.compile(r"\[MESH\].*?vertices=(\d+) faces=(\d+) "
                   r"volume=([-\d.eE+]+) watertight=(True|False)")
_SPARSE = re.compile(r"\[SPARSE-COND\] on: threshold=[\d.]+\s+kept (\d+)/(\d+) "
                     r"image tokens.*?dropped (\d+)")

# EN condition-4 rejected_on_real_signal items (Task 11)
C4_REAL_SIGNAL_ITEMS = {2, 10, 13, 15}


def parse_geom(run_dir):
    """Last [MESH] + last [SPARSE-COND] in the log == the chosen iteration for
    cond-4 loops (matches the scored renders); the only one for cond 1-3."""
    lp = os.path.join(BASE, run_dir, "log.txt")
    txt = open(lp, encoding="utf-8", errors="replace").read()
    mm = _MESH.findall(txt)
    sp = _SPARSE.findall(txt)
    g = {}
    if mm:
        v, f, vol, wt = mm[-1]
        g.update(vertex_count=int(v), face_count=int(f), volume=float(vol),
                 watertight=(wt == "True"))
    if sp:
        k, tot, d = sp[-1]
        g.update(kept_tokens=int(k), total_tokens=int(tot), dropped_tokens=int(d),
                 kept_token_fraction=round(int(k) / int(tot), 4))
    return g


def pearson(xs, ys):
    xs = [float(x) for x in xs]
    ys = [float(y) for y in ys]
    if len(xs) < 3 or st.pstdev(xs) == 0 or st.pstdev(ys) == 0:
        return None
    return round(st.correlation(xs, ys), 4)


def main():
    state = S.load_state(os.path.join(SW, "runs.tsv"))
    scores = {}
    for r in csv.DictReader(open(os.path.join(METRICS, "scores.csv"), encoding="utf-8")):
        scores[(r["group"], int(r["condition"]),
                # recover item index from run_id via sweep state below
                r["run_id"])] = r

    # map run_id -> (lang,item,cond)
    rid2key = {v["run_dir"]: k for k, v in state.items()}

    rows = []
    for (lang, item, cond), v in sorted(state.items()):
        if lang != "en" or cond not in (2, 3, 4):
            continue
        if not (S._is_done(v["status"]) and S.run_dir_complete(v["run_dir"])):
            continue
        rid = v["run_dir"]
        sc = scores.get(("EN", cond, rid))
        if sc is None:
            continue
        g = parse_geom(rid)
        rows.append({
            "item": item, "condition": cond, "run_id": rid,
            "clip_intent": float(sc["clip_intent"]),
            "imagereward_intent": float(sc["imagereward_intent"]),
            "final_verdict": sc["final_verdict"],
            "identity_classification": sc["identity_classification"],
            "watertight": g.get("watertight"),
            "volume": g.get("volume"),
            "vertex_count": g.get("vertex_count"),
            "face_count": g.get("face_count"),
            "kept_tokens": g.get("kept_tokens"),
            "dropped_tokens": g.get("dropped_tokens"),
            "kept_token_fraction": g.get("kept_token_fraction"),
        })

    by = {(r["item"], r["condition"]): r for r in rows}
    c2 = {r["item"]: r for r in rows if r["condition"] == 2}
    c3 = {r["item"]: r for r in rows if r["condition"] == 3}
    c4 = {r["item"]: r for r in rows if r["condition"] == 4}

    # ---- (a) Pearson r WITHIN condition 3 ----------------------------
    c3l = [c3[i] for i in sorted(c3)]
    corr_c3 = {}
    for fld in ("volume", "vertex_count", "face_count", "kept_token_fraction"):
        corr_c3[f"clip_intent~{fld}"] = pearson([r["clip_intent"] for r in c3l],
                                                [r[fld] for r in c3l])
        corr_c3[f"imagereward_intent~{fld}"] = pearson(
            [r["imagereward_intent"] for r in c3l], [r[fld] for r in c3l])

    # ---- (b) paired cond-2 vs cond-3 ------------------------------
    paired = []
    for i in sorted(set(c2) & set(c3)):
        a, b = c2[i], c3[i]
        paired.append({
            "item": i, "prompt": S.EN_PROMPTS[i - 1],
            "vol_c2": a["volume"], "vol_c3": b["volume"],
            "d_vol": round(b["volume"] - a["volume"], 6),
            "d_vol_ratio": round(b["volume"] / a["volume"], 3) if a["volume"] else None,
            "verts_c2": a["vertex_count"], "verts_c3": b["vertex_count"],
            "d_verts": b["vertex_count"] - a["vertex_count"],
            "faces_c2": a["face_count"], "faces_c3": b["face_count"],
            "d_faces": b["face_count"] - a["face_count"],
            "wt_c2": a["watertight"], "wt_c3": b["watertight"],
            "kept_frac_c3": b["kept_token_fraction"],
            "clip_c2": round(a["clip_intent"], 4), "clip_c3": round(b["clip_intent"], 4),
            "d_clip": round(b["clip_intent"] - a["clip_intent"], 4),
            "ir_c2": round(a["imagereward_intent"], 4),
            "ir_c3": round(b["imagereward_intent"], 4),
            "d_ir": round(b["imagereward_intent"] - a["imagereward_intent"], 4),
        })
    corr_paired = {}
    for fld in ("d_vol", "d_verts", "d_faces", "kept_frac_c3"):
        corr_paired[f"d_clip~{fld}"] = pearson([p["d_clip"] for p in paired],
                                               [p[fld] for p in paired])
        corr_paired[f"d_clip~abs_{fld}"] = pearson(
            [p["d_clip"] for p in paired], [abs(p[fld]) for p in paired])

    # ---- (c) overlap: c4 rejected_on_real_signal vs largest c3 CLIP drop ----
    drop_rank = sorted(paired, key=lambda p: p["d_clip"])           # most negative first
    abs_c3_rank = sorted(c3l, key=lambda r: r["clip_intent"])        # lowest c3 clip first
    overlap = {
        "c4_rejected_on_real_signal_items": sorted(C4_REAL_SIGNAL_ITEMS),
        "c3_paired_clip_drop_order(item,d_clip)":
            [(p["item"], p["d_clip"]) for p in drop_rank],
        "their_rank_in_paired_drop(1=biggest_drop)":
            {i: next((n for n, p in enumerate(drop_rank, 1) if p["item"] == i), None)
             for i in sorted(C4_REAL_SIGNAL_ITEMS)},
        "c3_lowest_abs_clip_order(item,clip_c3)":
            [(r["item"], round(r["clip_intent"], 4)) for r in abs_c3_rank],
        "their_rank_in_abs_c3(1=lowest_clip)":
            {i: next((n for n, r in enumerate(abs_c3_rank, 1) if r["item"] == i), None)
             for i in sorted(C4_REAL_SIGNAL_ITEMS)},
    }

    out = {
        "n_cond3": len(c3l), "n_cond2": len(c2), "n_paired_c2_c3": len(paired),
        "pearson_within_cond3": corr_c3,
        "pearson_paired_dclip_vs_dgeom": corr_paired,
        "paired_table": paired,
        "c3_rows": c3l,
        "c4_realsignal_overlap": overlap,
    }
    json.dump(out, open(os.path.join(METRICS, "geom_corr_task15.json"), "w"),
              ensure_ascii=False, indent=2)
    with open(os.path.join(METRICS, "geom_corr_task15.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(paired[0].keys()))
        w.writeheader()
        w.writerows(paired)

    # ---- console -------------------------------------------------
    print(f"EN cond3 n={len(c3l)}   cond2 n={len(c2)}   paired(c2&c3) n={len(paired)}\n")
    print("=" * 78)
    print("(a) Pearson r WITHIN condition 3  (n=%d)" % len(c3l))
    print("=" * 78)
    for k, v in corr_c3.items():
        print(f"  {k:38} r = {v}")

    print("\n" + "=" * 78)
    print("(b) paired cond-2 -> cond-3, per prompt  (sorted by d_clip, most negative first)")
    print("=" * 78)
    hdr = (f"{'#':>2} {'d_clip':>8} {'d_ir':>8} {'vol c2->c3 (x)':>20} "
           f"{'d_verts':>9} {'d_faces':>9} {'wt c2/c3':>9} {'keptfrac':>8}  prompt")
    print(hdr)
    for p in drop_rank:
        print(f"{p['item']:>2} {p['d_clip']:>8.4f} {p['d_ir']:>8.3f} "
              f"{p['vol_c2']:.3f}->{p['vol_c3']:.3f} ({p['d_vol_ratio']}x) ".rjust(21)
              + f"{p['d_verts']:>9} {p['d_faces']:>9} "
              f"{str(p['wt_c2'])[0]}/{str(p['wt_c3'])[0]:>7} {p['kept_frac_c3']:>8}  "
              f"{p['prompt']}")
    print("\n  Pearson r (paired, n=%d):" % len(paired))
    for k, v in corr_paired.items():
        print(f"    {k:22} r = {v}")

    print("\n" + "=" * 78)
    print("(c) EN cond-4 rejected_on_real_signal items {2,10,13,15} vs largest c3 CLIP drop")
    print("=" * 78)
    print("  paired d_clip order (item, d_clip), biggest drop first:")
    print("   ", overlap["c3_paired_clip_drop_order(item,d_clip)"])
    print("  rank of {2,10,13,15} in that order (1 = biggest drop):",
          overlap["their_rank_in_paired_drop(1=biggest_drop)"])
    print("  rank of {2,10,13,15} by lowest absolute cond-3 clip_intent (1 = lowest):",
          overlap["their_rank_in_abs_c3(1=lowest_clip)"])

    print(f"\nwrote {METRICS}/geom_corr_task15.{{json,csv}}")


if __name__ == "__main__":
    main()

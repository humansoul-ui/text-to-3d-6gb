# Week 7 — Hunyuan3D-2mini external benchmark (image→3D geometry reference)

Hunyuan3D-2mini is **not** part of the pipeline. This benchmark is an external
quality reference for the image→3D stage only, over the 20 English held-out
items (`final_ablation_sweep.EN_PROMPTS`, EN condition-3 runs of sweep
`20260831-095548`).

Artefacts:
- meshes `results/eval/hunyuan_benchmark/20260901-234659/item{01..20}/mesh.glb`
- neutral renders `results/week7_hunyuan_sweep/renders_{triposr,hunyuan}/item{NN}/view_{00..05}.png`
- diagnostics `results/week7_hunyuan_sweep/diagnostics.tsv`
- comparison sheets `results/week7_render_validation/compare_hunyuan_sweep_item{01..20}.png`
- scores `results/eval/neutral_scores/20260903-181726/{scores.csv,summary.csv,meta.json}` (commit `1d90f1c`)

---

## Protocol

Both backbones get the **identical rembg-masked input** — the RGBA
`results/baseline/<run_id>/image_masked.png` from the EN condition-3 run — fed
in each backbone's native way (TripoSR: grey composite + `resize_foreground`;
Hunyuan: `ImageProcessorV2` recenter/resize, `border_ratio` 0.15). Hunyuan's
own `BackgroundRemover` is **never constructed or called** — its pipeline does
not auto-run one; the shared rembg mask is the only foreground signal.

- seed 42, one sample per item, no reruns for aesthetics, no cherry-picking.
- Hunyuan **stock defaults, unchanged**: `num_inference_steps=50`,
  `guidance_scale=5.0`, `octree_resolution=384`, `num_chunks=8000`, fp16.
- Both meshes rendered by the **same** software renderer
  (`pipeline/render/render_mesh_views.py`) under **identical cameras**: the
  default `TSR.render()` rig (`get_spherical_cameras`, elevation 0°, distance
  1.9, fovy 40°), 6 views at azimuth 0/60/…/300°, neutral flat-grey Lambertian
  head-light shading, white background, no vertex colour / no glTF material.
- Per-item score = **mean over the 6 views** (Week-6 convention in
  `compute_metrics.py`). No montage scoring.
- Normalisation applied identically to every mesh: translate to bbox centre,
  scale so max half-extent = 0.5. Frozen — not switched to bounding-sphere or
  footprint normalisation, not special-cased for tall objects.

### Protocol asymmetries — stated plainly, deliberately **not** equalised

- **Hunyuan is generative** (flow-matching DiT, 50 sampling steps) at
  **octree_resolution 384**; **TripoSR is feed-forward** (single LRM pass),
  meshed by marching cubes at **resolution 256**.
- Hunyuan is configured **favourably** as the external reference — higher mesh
  resolution, its stock generative settings. The resolution/paradigm asymmetry
  is documented here, not engineered away. Every quantitative comparison below
  is read with that asymmetry in mind.
- TripoSR meshes come pre-fit to a ~±0.5 *footprint*; Hunyuan meshes come
  pre-fit with their *longest axis* at ±1.0 (see `diagnostics.tsv` `ext_*`).
  Under normalise-by-longest-axis this makes tall/thin Hunyuan objects render
  smaller in frame — this is the `frame_coverage` gap, treated as a diagnostic
  and a confound (below), never corrected.

---

## Per-item results (6-view means)

`cf` = CLIP vs `ref_full` (verbatim `EN_PROMPTS[i-1]`); `co` = CLIP vs
`ref_object` (`"a <obj>"`, obj from `verify.parse_object`); `fcov` =
`frame_coverage_mean` (fraction of non-white pixels, mean over 6 views).
`d` = Hunyuan − TripoSR.

| # | prompt | cf_T | cf_H | d(cf) | co_T | co_H | d(co) | fcov_T | fcov_H |
|--|--|--|--|--|--|--|--|--|--|
| 1 | a round black metal wall clock | 0.571 | 0.666 | +0.095 | 0.598 | 0.694 | +0.096 | 0.388 | 0.302 |
| 2 | a square wooden wall clock with a geometric pattern | 0.411 | 0.538 | +0.127 | 0.551 | 0.630 | +0.079 | 0.259 | 0.044 |
| 3 | a tall glass candle holder | 0.684 | 0.692 | +0.008 | 0.689 | 0.720 | +0.032 | 0.431 | 0.276 |
| 4 | a black iron candle holder | 0.603 | 0.680 | +0.077 | 0.684 | 0.752 | +0.068 | 0.321 | 0.242 |
| 5 | a tall green ceramic vase | 0.526 | 0.736 | +0.209 | 0.639 | 0.804 | +0.165 | 0.421 | 0.221 |
| 6 | a white vase with a striped pattern | 0.638 | 0.823 | +0.185 | 0.653 | 0.814 | +0.161 | 0.370 | 0.326 |
| 7 | a red leather lounge chair | 0.632 | 0.679 | +0.047 | 0.783 | 0.767 | −0.016 | 0.334 | 0.377 |
| 8 | a folding wooden chair | 0.725 | 0.779 | +0.055 | 0.749 | 0.791 | +0.042 | 0.160 | 0.165 |
| 9 | a yellow plastic tape measure | 0.479 | 0.593 | +0.114 | 0.538 | 0.665 | +0.127 | 0.343 | 0.158 |
| 10 | a plain green alarm clock | 0.547 | 0.620 | +0.073 | 0.590 | 0.642 | +0.052 | 0.371 | 0.351 |
| 11 | a white porcelain teapot with a floral pattern | 0.656 | 0.750 | +0.094 | 0.724 | 0.848 | +0.124 | 0.292 | 0.166 |
| 12 | a bronze horse figurine | 0.730 | 0.736 | +0.006 | 0.703 | 0.743 | +0.039 | 0.285 | 0.213 |
| 13 | a round marble table | 0.521 | 0.495 | −0.026 | 0.542 | 0.571 | +0.030 | 0.439 | 0.898 |
| 14 | a green three-seat fabric sofa | 0.413 | 0.499 | +0.086 | 0.551 | 0.611 | +0.060 | 0.242 | 0.544 |
| 15 | a double bed with a black metal frame | 0.508 | 0.722 | +0.214 | 0.617 | 0.662 | +0.045 | 0.458 | 0.176 |
| 16 | a blue ceramic plate with a geometric pattern | 0.560 | 0.552 | −0.008 | 0.639 | 0.684 | +0.044 | 0.391 | 0.332 |
| 17 | a plain wooden salad bowl | 0.564 | 0.749 | +0.185 | 0.634 | 0.765 | +0.131 | 0.364 | 0.220 |
| 18 | a red pipe wrench | 0.560 | 0.720 | +0.160 | 0.628 | 0.764 | +0.137 | 0.288 | 0.062 |
| 19 | a Phillips screwdriver with a blue handle | 0.417 | 0.624 | +0.207 | 0.566 | 0.704 | +0.139 | 0.370 | 0.093 |
| 20 | a striped ceramic mug | 0.698 | 0.767 | +0.069 | 0.690 | 0.784 | +0.094 | 0.391 | 0.353 |

Degeneracy flags from Task 21 (fixed before any score existed): **items 2, 13,
14** — Hunyuan produced, respectively, only the clock hands as a flat cross; a
solid near-cubic block; a hollow open box. The 17-item subset excludes these.

---

## Aggregates

### CLIP (primary metric)

**All 20 items (n = 20):**

| metric | TripoSR mean | Hunyuan mean | mean(H−T) | sd(H−T) | favours H | favours T |
|--|--|--|--|--|--|--|
| clip_full   | 0.5722 | 0.6710 | **+0.0988** | 0.0752 | 18 | 2 |
| clip_object | 0.6383 | 0.7208 | **+0.0825** | 0.0505 | 19 | 1 |

**17-item subset (exclude 2, 13, 14; n = 17):**

| metric | TripoSR mean | Hunyuan mean | mean(H−T) | sd(H−T) | favours H | favours T |
|--|--|--|--|--|--|--|
| clip_full   | 0.5940 | 0.6993 | **+0.1053** | 0.0750 | 16 | 1 |
| clip_object | 0.6543 | 0.7414 | **+0.0871** | 0.0529 | 16 | 1 |

TripoSR-favouring items: clip_full → {13, 16} (20-set), {16} (17-subset);
clip_object → {7} (both sets).

### ImageReward (secondary)

**All 20 items (n = 20):**

| metric | TripoSR mean | Hunyuan mean | mean(H−T) | sd(H−T) | favours H | favours T |
|--|--|--|--|--|--|--|
| imagereward_full   | −2.0786 | −1.8935 | +0.1851 | 0.5408 | 13 | 7 |
| imagereward_object | −1.8811 | −0.9528 | +0.9283 | 0.8428 | 17 | 3 |

**17-item subset (n = 17):**

| metric | TripoSR mean | Hunyuan mean | mean(H−T) | sd(H−T) | favours H | favours T |
|--|--|--|--|--|--|--|
| imagereward_full   | −2.0455 | −1.8290 | +0.2165 | 0.5833 | 12 | 5 |
| imagereward_object | −1.8130 | −0.7409 | +1.0721 | 0.8316 | 16 | 1 |

`clip_full` / `clip_object` disagree on the winner for **items 7, 13, 16**
(listed, not explained): 7 → cf favours Hunyuan / co favours TripoSR;
13, 16 → cf favours TripoSR / co favours Hunyuan.

---

## Cost (per item, on the GTX 1660Ti)

| | Hunyuan3D-2mini | TripoSR |
|--|--|--|
| wall time | **40.6 min** (mean over 20; 2402–2582 s; 50 diffusion steps + ~7134-chunk volume decode) | **≈ 68 s** (stages 4+5: i23d ~34 s + NeRF render ~34 s) |
| VRAM peak (torch reserved) | **5166 MiB** (identical on all 20) | **3331 MiB** (i23d stage; nvidia-smi system peak) |

20-item Hunyuan sweep: 13.5 h pure inference (one OS reboot + one manual
pause; resumable per item, 0 failures).

---

## Confound check — frame_coverage vs clip_object

Pearson / Spearman correlation between `frame_coverage_mean` and `clip_object`:

| grouping | n | Pearson r | Spearman r |
|--|--|--|--|
| pooled (both backbones) | 40 | −0.425 | −0.448 |
| within TripoSR | 20 | −0.232 | −0.164 |
| within Hunyuan | 20 | −0.451 | −0.150 |

Mean `frame_coverage`: TripoSR 0.346, Hunyuan 0.276 (**H−T = −0.070** —
Hunyuan renders fill *less* frame). Mean `clip_object`: TripoSR 0.6383, Hunyuan
0.7208 (**H−T = +0.0825**). Pooled OLS slope
d(clip_object)/d(coverage) = **−0.242** per unit coverage → the −0.070 coverage
difference predicts a framing contribution of **≈ +0.017** clip_object, against
an actual gap of **+0.0825**.

> **At most ~20% of the clip_object gap is attributable to framing, and the
> confound's direction favours Hunyuan (it is the lower-coverage backbone and
> lower coverage associates with higher clip_object); the gap survives it.**
> Not corrected (`frame_coverage` is a diagnostic only).

---

## Metric-validity finding

The item-13 Hunyuan mesh is a visibly wrong **solid near-cubic block** and had
the **highest** `frame_coverage_mean` of any render in the benchmark (**0.898**,
vs a benchmark-wide mean ~0.31). It received the **LOWEST** Hunyuan
`clip_object` of all 20 items (**0.5714**), ranking **35 / 40** across all
(item, backbone) rows; its TripoSR counterpart ranks 39/40. Items 2 and 14 (the
other two degeneracy flags) also sit in the bottom 4 of the 20 Hunyuan
`clip_object` values (0.630, 0.611). Their ImageReward scores are at the floor
(~−2.27). **CLIP was not fooled by frame-fill** — the near-cubic block did not
score well despite maximal coverage.

---

## Reproduction

Run from the project root. `results/` is gitignored; regenerating overwrites in
place (all steps resumable).

```bash
# 1. Hunyuan sweep — 20 meshes (stock defaults, seed 42), ~13.5 h
envs/hunyuan3d/bin/python scripts/eval/hunyuan_benchmark.py \
    --items 1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20 \
    --out-dir results/eval/hunyuan_benchmark/<timestamp>

# 2. Neutral renders (both backbones) + diagnostics.tsv + 20 comparison sheets
envs/triposr/bin/python scripts/eval/hunyuan_sweep_postprocess.py \
    --hunyuan-dir results/eval/hunyuan_benchmark/<timestamp> \
    --out-dir     results/week7_hunyuan_sweep

# 3. CLIP + ImageReward scoring (this benchmark's numbers)
envs/eval_metrics/bin/python scripts/eval/score_neutral_renders.py
#   -> results/eval/neutral_scores/<timestamp>/{scores.csv,summary.csv,meta.json}

# render a single mesh with the software renderer (any .obj or .glb)
envs/triposr/bin/python pipeline/render/render_mesh_views.py \
    --mesh <mesh.obj|mesh.glb> --output-dir <dir> --n-views 6 --resolution 256
```

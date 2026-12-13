# Thesis evidence pack — every result-chapter number with its source file

Read-only compilation. Every value below is read from the result file cited on
its row, not from `CLAUDE.md`, `results/handoff/week6_handoff_context.md`, or
memory. Section F compares each against those two documents.

Paths are repo-relative. `FAS` = `results/eval/final_ablation_sweep/20260831-095548`.
`MET` = `results/eval/metrics/20260901-105021`. `NS` =
`results/eval/neutral_scores/20260903-181726`.

---

## A. HELD-OUT ABLATION (Week 6)

### A.1 EN artefact counts per condition + cond-4 accept

| quantity | value | source |
|--|--|--|
| en_cond1 artefacts (done/expected) | 20 / 20 | `FAS/summary.json` → `artifacts_done.en_cond1` |
| en_cond2 artefacts | 19 / 20 | `FAS/summary.json` → `artifacts_done.en_cond2` |
| en_cond3 artefacts | 20 / 20 | `FAS/summary.json` → `artifacts_done.en_cond3` |
| en_cond4 artefacts | 20 / 20 | `FAS/summary.json` → `artifacts_done.en_cond4` |
| fa_cond4 artefacts | 20 / 20 | `FAS/summary.json` → `artifacts_done.fa_cond4` |
| `runs.tsv` line count en cond2 | 21 (20 items + 1 en14c2 retry, both `error-rc1`) | `FAS/runs.tsv` |
| cond-4 EN raw accept | **16/20** | `FAS/summary.json` → `accept_cond4_en` |
| cond-4 FA raw accept | **10/20** | `FAS/summary.json` → `accept_cond4_fa` |

### A.2 Cond-4 correctness classification (Task 11), both languages

| class | EN | FA | source |
|--|--|--|--|
| genuine_accept | 16 | 6 | `FAS/summary.json` → `cond4_classification.breakdown_{EN,FA}` |
| coverage_gap_accept | 0 | 1 | ″ |
| spurious_accept | 0 | 3 | ″ |
| correctly_rejected | 0 | 7 | ″ |
| rejected_on_real_signal | **4** | **3** | ″ |

Also present verbatim in `results/eval/final_ablation_summary.md` (raw accept
16/20 EN, 10/20 FA; genuine accept 16/20 EN, 6/20 FA).

### A.3 clip_intent: spurious_accept vs genuine_accept (cond 4)

| group | n | mean clip_intent | source |
|--|--|--|--|
| spurious_accept (EN+FA) | 3 | **0.5800** | `MET/aggregates_corrected.json` → `part2_cond4_by_identity_class.EN+FA.spurious_accept.clip_intent.mean` |
| genuine_accept (EN+FA) | 22 | **0.7258** | ″ `.genuine_accept.clip_intent.mean` |
| genuine_accept (EN only) | 16 | 0.7214 | ″ `.EN.genuine_accept.clip_intent.mean` |
| rejected_on_real_signal (EN only) | 4 | 0.6000 | ″ `.EN.rejected_on_real_signal.clip_intent.mean` |
| FA clip gap self−intent, spurious_accept | 3 | +0.1200 | ″ `part3_cond4_FA_gap_by_identity_class.spurious_accept.clip_gap_self_minus_intent.mean` |
| FA clip gap self−intent, genuine_accept | 6 | +0.0120 | ″ `.genuine_accept.clip_gap_self_minus_intent.mean` |

### A.4 en14c2 N/A + cause

| field | value | source |
|--|--|--|
| status | excluded from cond-2 denominator (cond-2 EN = 19/19 usable) | `FAS/summary.json` → `cond4_classification.note_en14c2` |
| cause | TripoSR skimage marching-cubes `ValueError: Surface level must be within volume data range`; runs fine in cond 3/4 where `--use-sparse-cond` is on | ″ ; also `FAS/runs.tsv` (en 14 2 → `error-rc1`, two attempts) |
| n_rows scored | 99 (en14c2 = N/A, no renders) | `MET/aggregates_corrected.json` → `n_rows` = 99 ; `MET/meta.json` |

### A.5 EN per-condition CLIP / ImageReward (all 20 EN, cond2 n=19)

| cond | name | n | clip_intent mean±std | imagereward_intent mean±std | clip_self mean | imagereward_self mean | source |
|--|--|--|--|--|--|--|--|
| 1 | baseline | 20 | 0.7364 ± 0.0732 | −0.6310 ± 1.0426 | 0.7364 | −0.6310 | `MET/aggregates_corrected.json` → `part1_EN_per_condition.1` |
| 2 | +refiner | 19 | 0.7176 ± 0.0867 | −0.9201 ± 0.9601 | 0.7454 | −0.9703 | ″ `.2` |
| 3 | +refiner+sparse | 20 | **0.6758** ± 0.1016 | −1.4776 ± 0.8854 | 0.6972 | −1.4568 | ″ `.3` |
| 4 | +refiner+sparse+verify | 20 | 0.6971 ± 0.0843 | −1.4039 ± 0.8632 | 0.7139 | −1.3903 | ″ `.4` |

---

## B. REJECTED EXPERIMENTS (negative findings)

### B.1 NLLB fa→en litmus

| field | value | source |
|--|--|--|
| pre-committed criterion | "NLLB adopted only if its score is **strictly greater than 5/12**" | `experiments/nllb_litmus.py` lines 7–8 (module docstring); restated line 293 |
| criterion fixed before result | criterion is in the script's module docstring, i.e. written into the tool prior to running it | `experiments/nllb_litmus.py` (docstring precedes `main()`) |
| Qwen3-1.7B two-stage (1a) score | 5/12 | `results/experiments/nllb_litmus/20260830-080849/results.json` → `qwen3_count` = 5 ; `.../table.txt` footer "Qwen3: 5/12" |
| NLLB-200-distilled-600M score | 5/12 | ″ `nllb_count` = 5 ; table.txt footer "NLLB: 5/12" |
| decision | not > 5/12 → **REJECTED**; Qwen3 two-stage stays default | ″ (5 == 5, criterion is strict `>`); per-row P/F in `table.txt` |

### B.2 Task 9 translation-fidelity self-check

| field | value | source |
|--|--|--|
| pre-committed rule | "**ADOPT iff** all 5 reliable cases → flagged reliable (0 false positives) **AND** ≥ 5 of 7 unreliable cases → flagged unreliable" | `experiments/translation_fidelity_litmus.py` lines 15–16 (module docstring); `adopt = (rel_ok == n_rel) and (unrel_ok >= 5)` line 106 |
| criterion fixed before result | rule is in the script docstring and hard-coded at line 106, prior to `main()` | `experiments/translation_fidelity_litmus.py` |
| reliable flagged reliable | 5/5 | **NO persisted result file** — script prints only, writes nothing under `results/`. Counts stated in `CLAUDE.md` and `results/handoff/week6_handoff_context.md §4`; not independently verifiable from a result file. |
| unreliable flagged unreliable | 0/7 (need ≥ 5) → **DO NOT ADOPT** | same — no result file |
| labels (reliable/unreliable id lists) | reliable = A01 A03 A07 A11 A12 ; unreliable = A02 A04 A05 A06 A08 A09 A10 | `experiments/translation_fidelity_litmus.py` lines 11–12, 35–46 |

### B.3 16-way multiple-choice identity collapse

| check | pre-fix (N-way, 16 options) | post-fix (binary) | source |
|--|--|--|--|
| `week5_verify_regression` | **5/9** ("MISMATCH — inspect above") | 9/9 ("REGRESSION-CLEAN") | pre: `results/experiments/week5_verifier_litmus/20260830-181529_regression.txt` line 123 ; post (latest): `.../20260901-113814_regression.txt` line 123 |
| `week6_verifier_scope_litmus` week-5 accepts still accept | **4/7** ("REGRESSION") | 7/7 ("OK — no regression") | pre: `results/experiments/week6_verifier_scope/20260830-181822_scope_litmus.txt` line 118 ; post (latest): `.../20260901-114103_scope_litmus.txt` line 118 |
| `week6` 8-sample accept rate | 5/8 | 8/8 | pre: `.../20260830-181822_scope_litmus.txt` line 120 ; post: `.../20260901-114103_scope_litmus.txt` line 120 |
| criterion fixed before result | both litmus scripts assert against a fixed expected-verdict list per case (`want True/False`, `[OK]/[BAD]` printed per row) | `.../20260830-181529_regression.txt` (per-case `(want ...)`) ; `.../*_scope_litmus.txt` (`week5=... -> new=...`) |

---

## C. SPARSE CONDITIONING (Patch #2)

### C.1 clip_intent decline baseline → cond 3

| step | clip_intent | imagereward_intent | source |
|--|--|--|--|
| cond 1 (baseline) | 0.7364 | −0.6310 | `MET/aggregates_corrected.json` → `part1_EN_per_condition.1` |
| cond 3 (+refiner+sparse) | 0.6758 | −1.4776 | ″ `.3` |
| Δ (cond3 − cond1) | **−0.0606** clip / **−0.8466** IR | | (arithmetic on the two rows above) |

### C.2 Rejected mesh-size hypothesis — within-cond-3 Pearson r

| pair | r | source (`MET/geom_corr_task15.json` → `pearson_within_cond3`) |
|--|--|--|
| clip_intent ~ volume | −0.1069 | `.clip_intent~volume` |
| clip_intent ~ vertex_count | −0.1323 | `.clip_intent~vertex_count` |
| clip_intent ~ face_count | −0.1310 | `.clip_intent~face_count` |
| imagereward_intent ~ volume | −0.2426 | `.imagereward_intent~volume` |
| imagereward_intent ~ vertex_count | −0.2212 | `.imagereward_intent~vertex_count` |
| imagereward_intent ~ face_count | −0.2209 | `.imagereward_intent~face_count` |
| item 13 d_clip cond2→cond3 (largest geom change: d_vol_ratio 24.36, d_verts +104 563) | **+0.0041** | `MET/geom_corr_task15.csv` row `item=13` |
| item 2 d_clip cond2→cond3 (largest CLIP drop; d_vol 0.0024→0.0417) | **−0.1436** | `MET/geom_corr_task15.csv` row `item=2` |

### C.3 kept_token_fraction correlation (within cond 3)

| pair | r | source (`MET/geom_corr_task15.json` → `pearson_within_cond3`) |
|--|--|--|
| clip_intent ~ kept_token_fraction | **+0.6725** | `.clip_intent~kept_token_fraction` |
| imagereward_intent ~ kept_token_fraction | **+0.5447** | `.imagereward_intent~kept_token_fraction` |

### C.4 Binary-threshold watertightness / volume inflation ("a red ceramic vase", seed 42)

Source: `results/experiments/week4_sparse_cond_litmus/summary.json` (per-tag) and
`.../summary_step3_continuous.json` (`volume_ratio`).

| tag | tokens kept | volume | volume ÷ baseline | watertight | source |
|--|--|--|--|--|--|
| baseline | 1025 | 0.144508 | 1.000 | True | `summary.json[0]` |
| noop all-fg mask | 1025 | 0.144508 | 1.000 (SHA-identical `27bced1d…`) | True | `summary.json[1]` |
| sparse T=0.1 | 314 | 0.228244 | **1.579** | True | `summary.json` tag `sparse_mesh_T0.1` ; `summary_step3_continuous.json.T0.1.vs_baseline.volume_ratio` = 1.5794512 |
| sparse T=0.5 | 282 | 0.324422 | **2.245** | **False** | `summary.json` tag `sparse_mesh_T0.5` (`watertight:false`) |
| sparse T=0.9 | 259 | 0.359378 | **2.487** | True | `summary.json` tag `sparse_mesh_T0.9` |
| continuous frac-mask | (mask_mean 0.277) | 0.031692 | **0.219** | **False** | `summary_step3_continuous.json.continuous.vs_baseline.volume_ratio` = 0.2193072 |
| extreme 5-token mask | 5 | 0.312382 | 2.162 | True | `summary.json` tag `extreme_center_mesh` |

Binary-threshold volume-inflation range: **1.58× – 2.49×** (T0.1 → T0.9);
continuous mask collapses to **0.22×**, not watertight.

---

## D. HUNYUAN BENCHMARK (Week 7)

All values recomputed directly from `NS/summary.csv` (per-item 6-view means, one
row per item×backbone). `cf` = `clip_full`, `co` = `clip_object`, `ir_f` =
`imagereward_full`, `ir_o` = `imagereward_object`, `fcov` = `frame_coverage_mean`.
Means match `results/eval/week7_hunyuan_benchmark_summary.md`.

### D.1 CLIP aggregates (primary)

**All 20 items (n = 20):**

| metric | TripoSR mean | Hunyuan mean | mean(H−T) | sd(H−T)† | favours H | favours T | source |
|--|--|--|--|--|--|--|--|
| clip_full | 0.5722 | 0.6710 | **+0.0988** | 0.0733 / 0.0752 | 18 | 2 | `NS/summary.csv` |
| clip_object | 0.6383 | 0.7208 | **+0.0825** | 0.0492 / 0.0505 | 19 | 1 | `NS/summary.csv` |

**17-item subset (exclude items 2, 13, 14; n = 17):**

| metric | TripoSR mean | Hunyuan mean | mean(H−T) | sd(H−T)† | favours H | favours T | source |
|--|--|--|--|--|--|--|--|
| clip_full | 0.5940 | 0.6993 | **+0.1053** | 0.0728 / 0.0750 | 16 | 1 | `NS/summary.csv` |
| clip_object | 0.6543 | 0.7414 | **+0.0871** | 0.0513 / 0.0529 | 16 | 1 | `NS/summary.csv` |

† population sd / sample sd (ddof=1). `week7_hunyuan_benchmark_summary.md`
reports the sample sd (0.0752, 0.0505, 0.0750, 0.0529).

### D.2 ImageReward aggregates (secondary)

| metric | set | TripoSR | Hunyuan | mean(H−T) | favours H | favours T | source |
|--|--|--|--|--|--|--|--|
| imagereward_full | 20 | −2.0786 | −1.8935 | +0.1851 | 13 | 7 | `NS/summary.csv` |
| imagereward_object | 20 | −1.8811 | −0.9528 | +0.9283 | 17 | 3 | `NS/summary.csv` |
| imagereward_full | 17 | −2.0455 | −1.8290 | +0.2165 | 12 | 5 | `NS/summary.csv` |
| imagereward_object | 17 | −1.8130 | −0.7409 | +1.0721 | 16 | 1 | `NS/summary.csv` |

### D.3 clip_full vs clip_object sign-disagreement on the winner

| item | clip_full winner | clip_object winner | source |
|--|--|--|--|
| 7 (red leather lounge chair) | Hunyuan (+0.047) | TripoSR (−0.016) | `NS/summary.csv` |
| 13 (round marble table) | TripoSR (−0.026) | Hunyuan (+0.030) | `NS/summary.csv` |
| 16 (blue ceramic plate) | TripoSR (−0.008) | Hunyuan (+0.044) | `NS/summary.csv` |

### D.4 Cost / VRAM

| | Hunyuan3D-2mini | TripoSR | source |
|--|--|--|--|
| wall time / item | **40.6 min** mean (2402–2582 s over 20) | **≈ 68 s** (stages 4+5) | Hunyuan: `results/eval/hunyuan_benchmark/20260901-234659/runs.tsv` (`wall_s` column, mean of 20); TripoSR: `results/eval/week7_hunyuan_benchmark_summary.md` (i23d ~34 s + render ~34 s) |
| VRAM peak (torch reserved) | **5166 MiB** (identical on all 20) | **3331 MiB** (i23d stage, nvidia-smi system peak) | Hunyuan: `.../runs.tsv` `vram_peak_mib` column (5166.0 on every row); TripoSR: `results/eval/week7_hunyuan_benchmark_summary.md` |
| sweep total | 13.5 h inference, 20/20 `ok`, 0 failures | — | `.../runs.tsv` (all `status=ok`; Σ `wall_s` = 48 680 s) |

### D.5 Confound check — frame_coverage_mean vs clip_object

Recomputed from `NS/summary.csv`.

| grouping | n | Pearson r | Spearman r | source |
|--|--|--|--|--|
| pooled (both backbones) | 40 | **−0.4250** | **−0.4480** | `NS/summary.csv` |
| within TripoSR | 20 | −0.2315 | −0.1639 | `NS/summary.csv` |
| within Hunyuan | 20 | −0.4509 | −0.1504 | `NS/summary.csv` |

| quantity | value | source |
|--|--|--|
| mean frame_coverage TripoSR | 0.3458 | `NS/summary.csv` |
| mean frame_coverage Hunyuan | 0.2760 | `NS/summary.csv` |
| coverage H − T | **−0.0698** (Hunyuan fills less frame) | `NS/summary.csv` |
| framing share of the clip_object gap | "**at most ~20%**, and the confound's direction favours Hunyuan; the gap survives it" (pooled OLS slope ≈ −0.242/unit coverage × −0.070 coverage diff ≈ +0.017 predicted, vs +0.0825 actual) | `results/eval/week7_hunyuan_benchmark_summary.md` "Confound check" ; slope/estimate stated there, not in a machine-readable file |
| correction applied | none — `frame_coverage` is diagnostic only (F4) | `NS/meta.json` → `frozen_F1_F5.F4` |

### D.6 Item 13 (near-cubic block, coverage 0.898)

| quantity | value | source |
|--|--|--|
| item-13 Hunyuan frame_coverage_mean | **0.8984** — highest of all 40 (item,backbone) rows | `NS/summary.csv` ; also `results/week7_hunyuan_sweep/diagnostics.tsv` |
| item-13 Hunyuan clip_object | **0.5714** — lowest of the 20 Hunyuan clip_object values | `NS/summary.csv` |
| item-13 Hunyuan clip_object rank across 40 rows | **6th-lowest of 40** (equivalently 35/40 counting 1 = highest, as stated in `week7_hunyuan_benchmark_summary.md` / `CLAUDE.md`) | recomputed from `NS/summary.csv` |
| item-13 Hunyuan imagereward_object | −2.2747 (floor) | `NS/summary.csv` |
| items 2 / 14 Hunyuan clip_object | 0.6301 / 0.6113 — 3rd/2nd lowest of the 20 Hunyuan values (ranks 12 / 9 of 40) | `NS/summary.csv` |
| statement in summary | "CLIP was not fooled by frame-fill" | `results/eval/week7_hunyuan_benchmark_summary.md` "Metric-validity finding" |

### D.7 ref_full / ref_object table (all 20 — Task 22 Step 1)

`parse_object()` returned a value for every item (no STOP). Source: `NS/meta.json` → `refs`.

| item | ref_full | ref_object |
|--|--|--|
| 1 | a round black metal wall clock | a wall clock |
| 2 | a square wooden wall clock with a geometric pattern | a wall clock |
| 3 | a tall glass candle holder | a candle holder |
| 4 | a black iron candle holder | a candle holder |
| 5 | a tall green ceramic vase | a vase |
| 6 | a white vase with a striped pattern | a vase |
| 7 | a red leather lounge chair | a chair |
| 8 | a folding wooden chair | a chair |
| 9 | a yellow plastic tape measure | a tape measure |
| 10 | a plain green alarm clock | a clock |
| 11 | a white porcelain teapot with a floral pattern | a teapot |
| 12 | a bronze horse figurine | a horse |
| 13 | a round marble table | a table |
| 14 | a green three-seat fabric sofa | a sofa |
| 15 | a double bed with a black metal frame | a bed |
| 16 | a blue ceramic plate with a geometric pattern | a plate |
| 17 | a plain wooden salad bowl | a bowl |
| 18 | a red pipe wrench | a wrench |
| 19 | a Phillips screwdriver with a blue handle | a screwdriver |
| 20 | a striped ceramic mug | a mug |

---

## E. REGRESSIONS AND REPRODUCIBILITY

### E.1 Regression scripts — latest recorded pass counts

| script | latest result file | pass count |
|--|--|--|
| `experiments/week5_verify_regression.py` | `results/experiments/week5_verifier_litmus/20260901-113814_regression.txt` (line 123) | **9/9** "REGRESSION-CLEAN + fix confirmed" |
| `experiments/week6_verifier_scope_litmus.py` | `results/experiments/week6_verifier_scope/20260901-114103_scope_litmus.txt` (lines 118–121) | **7/7** week-5 accepts still accept; metal-wall-clock flip preserved; **8/8** sample set; PATTERNS question fires |

Not re-run in Week 7 (Task 24 is read-only). Both files dated 2026-09-01.

### E.2 Commit hashes

| week | commit(s) | date | subject | source |
|--|--|--|--|--|
| Week 6 | `c741d5d` | 2026-08-31 | "Week 6: Patch #11 fa->en eval — binary-identity verifier redesign + fa/en sweep" | `git log` |
| Week 6 | `1d90f1c` | 2026-09-01 | "Week 6-7: CLIP Score / ImageReward evaluation pipeline + held-out ablation analysis" | `git log` |
| Week 7 | `1a1ec8d` | 2026-09-03 | "Week 7: Hunyuan3D-2mini external benchmark — software mesh renderer, 20-item sweep, neutral-render CLIP/ImageReward comparison" | `git log` ; `git rev-parse HEAD` |

Week-7 commit contents (`git show --stat 1a1ec8d`): `.gitignore` (+9),
`CLAUDE.md` (+105), `MODELS.md` (+47), `pipeline/render/render_mesh_views.py`
(new, 436), `scripts/eval/hunyuan_benchmark.py` (new, 340),
`scripts/eval/hunyuan_sweep_postprocess.py` (new, 241),
`scripts/eval/score_neutral_renders.py` (new, 247). Working tree clean.

`NS/meta.json` records `"commit": "1d90f1c…"` — the HEAD at the time Task 22 ran
(before the Week-7 commit `1a1ec8d`).

---

## F. INCONSISTENCY REPORT

Comparison of every value in Sections A–E against `CLAUDE.md` and
`results/handoff/week6_handoff_context.md`. Result files not re-derived; the two
prose documents read as-is.

### F.1 Full agreement (within stated rounding)

The following match across result file, `CLAUDE.md`, and the handoff:

- A.1 artefact counts 20/19/20/20/20; cond-4 EN 16/20, FA 10/20.
- A.2 classification table EN {16,0,0,0,4} / FA {6,1,3,7,3}; rejected_on_real_signal EN 4 / FA 3.
- A.3 spurious_accept clip_intent 0.580 (n=3) vs genuine_accept 0.726 (n=22, EN+FA); FA clip self−intent gap spurious +0.120 vs genuine +0.012.
- A.4 en14c2 cause (skimage marching-cubes "Surface level…"), excluded from cond-2 denominator, 99 runs scored.
- A.5 per-condition means 0.7364 / 0.7176 / 0.6758 / 0.6971 and std; clip_self [0.7364, 0.7454, 0.6972, 0.7139]; imagereward_self [−0.631, −0.9703, −1.4568, −1.3903].
- B.1 NLLB 5/12 = 5/12, criterion "strictly > 5/12", rejected.
- B.3 16-way collapse 9/9→5/9 and 7/7→4/7 (and 8/8→5/8 sample rate).
- C.2 mesh-size correlations −0.10…−0.13 (CLIP) / −0.22…−0.24 (IR); item 13 d_clip +0.004, item 2 d_clip −0.144, item 2 volume 0.002→0.042, item 13 vol ×24.4 / +104k verts.
- C.4 volume inflation T0.5 ≈ 2.2× (not watertight), T0.9 ≈ 2.5×, T0.1 ≈ 1.58× (watertight), continuous ≈ 0.22× (not watertight); T0.1 tokens kept 314.
- D.1 clip_full +0.099 (18/20), clip_object +0.082 (19/20); 17-subset +0.105 / +0.087 (16/17 each).
- D.4 cost 40.6 min vs ~68 s; VRAM 5166 vs 3331 MiB.
- D.5 confound pooled Pearson −0.425 / Spearman −0.448 (n=40); mean coverage T 0.346 / H 0.276; "at most ~20%", direction favours Hunyuan, not corrected.
- D.6 item 13 coverage 0.898 (highest), Hunyuan clip_object 0.5714 (lowest of the 20); "CLIP was not fooled by frame-fill".
- E.1 regression 9/9 and 7/7 (+ flip + 8/8).
- E.2 commit hashes `c741d5d`, `1d90f1c`, `1a1ec8d`.

### F.2 Disagreements / discrepancies

| # | item | result file | `CLAUDE.md` | `week6_handoff_context.md` | nature |
|--|--|--|--|--|--|
| 1 | Task 9 self-check 5/5 and 0/7 counts | **no result file exists** (`experiments/translation_fidelity_litmus.py` writes nothing under `results/`) | "5/5 … 0/7 (need ≥ 5)" (§ "Translation-fidelity self-check") | "5/5 reliable … 0/7 unreliable" (§4) | The two prose docs agree with each other; **cannot be verified against any result file**. Only the pre-committed rule (`≥ 5 of 7`) is checkable — it is in the script docstring (lines 15–16) and code (line 106). |
| 2 | item-13 Hunyuan clip_object rank | 6th-lowest of 40 rows (value 0.5714, recomputed from `NS/summary.csv`) | "rank 35/40" | not mentioned | Same fact, opposite rank direction: `CLAUDE.md` / `week7_hunyuan_benchmark_summary.md` count 1 = highest (40−6+1 = 35). The score value 0.571 agrees exactly. |
| 3 | sd(H−T) for the Week-7 CLIP deltas | population sd 0.0733 / 0.0492 / 0.0728 / 0.0513 (recomputed from `NS/summary.csv`) | quotes only means (+0.099, +0.082, +0.105, +0.087), no sd | n/a | `results/eval/week7_hunyuan_benchmark_summary.md` reports **sample** sd (0.0752 / 0.0505 / 0.0750 / 0.0529). Difference is ddof (÷n vs ÷(n−1)), ≈ +2.6 % relative. Means identical. |
| 4 | kept_token_fraction r | `MET/geom_corr_task15.json` = **0.6725** (clip), **0.5447** (IR) | "r ≈ +0.673 … +0.545" | "r ≈ +0.673 … +0.545" | 0.6725 rounded to 3 dp is 0.672 (round-half-to-even) or 0.673 (round-half-up); both docs use 0.673. Within rounding; flagged because it is a half-way value. |
| 5 | genuine_accept clip_intent, EN+FA | `MET/aggregates_corrected.json` = **0.7258** | "0.726" | "0.726" | Rounding (0.7258 → 0.726). Consistent. |
| 6 | label "Item 1 — EN per-condition means" | `MET/aggregates_corrected.json` field is `part1_EN_per_condition` — the **20-item EN aggregate**, not item 1 | `CLAUDE.md` heads the identical numbers "**Item 1** — EN per-condition means, both reference trends (n: cond1/3/4 = 20, cond2 = 19)" | handoff §6 labels the same numbers "EN group" / "per-condition" (no "Item 1") | Numbers match exactly; `CLAUDE.md`'s "Item 1" heading is a mislabel of an all-EN aggregate (the n = 20/19 in the same line contradicts a single item). Handoff is unambiguous. |
| 7 | `runs.tsv` en-cond2 line count | 21 lines for `en … 2 …` (20 items + 1 en14c2 `error-rc1` retry) | "cond-2 EN = 19/19 usable" (counts usable artefacts, not tsv lines) | same | Not a contradiction — different quantities (tsv attempt rows vs usable-artefact count). Noted for completeness. |
| 8 | `NS/meta.json` `commit` field | `1d90f1c` | Week-7 section is committed in `1a1ec8d` | handoff predates Week 7 | The scoring run (Task 22) executed before the Week-7 commit; `meta.json` correctly records the then-HEAD. Not a disagreement between sources; noted so the provenance chain is explicit. |

### F.3 Not checkable

- Section D.5 "pooled OLS slope ≈ −0.242" and "framing contribution ≈ +0.017":
  stated only in `results/eval/week7_hunyuan_benchmark_summary.md` prose; no
  machine-readable file holds the regression coefficient. The Pearson/Spearman
  correlations it rests on (D.5) are reproducible from `NS/summary.csv` and
  match.
- Section B.2 counts (5/5, 0/7): see F.2 #1 — no result file.

# Commit map

The public history was rewritten once before release (author e-mail replaced with a GitHub noreply address; one personal name removed from CLAUDE.md). Commit hashes therefore differ from those quoted in older documents such as CLAUDE.md and docs/evidence. Hashes of third-party repositories and model snapshots (Hunyuan3D-2, TripoSR, Hugging Face revisions) are upstream hashes and are unchanged.

| original | public | subject |
|---|---|---|
| `08df887` | `243df08` | Fix human-eval HTML form: load sheet images automatically, not via manual file picker |
| `86a427f` | `01a8665` | Task 36: game-ready mesh check (thesis 6.2) -- committed inspection script |
| `16c8a28` | `94cc500` | Task 35: third language control (G3) -- French positive control |
| `22867db` | `835de9d` | Task 34B: per-item noise floor applied to verifier-loop, Hunyuan-gap, and mean-vs-sd confound |
| `71a9c53` | `875d8ea` | Task 34: expand seed noise floor to 20 items x 6 seeds (supervisor D1) |
| `90e030f` | `f1e6454` | Task 33B: second verifier model (Qwen2-VL-2B-Instruct), reproduces Task 28 Part B + Task 9 self-check (G2) |
| `cd77ef9` | `c4dd8f3` | Task 33 Part B: human-evaluation instrument (F1, F2) |
| `2225528` | `f1db1f4` | Task 32: sparse-conditioning threshold sweep (C1) |
| `607a82e` | `9fb33fc` | Task 31: renderer validation, multiplicity correction, structural geometry metrics, reproducibility manifest (supervisor items A9-A13, E2, F3-F4, I1-I2) |
| `a5cce71` | `400d848` | Task 30: resampling control for the inspector loop (B1-B5) |
| `6e39de1` | `b8972b7` | Task 29: mask-alignment + numerical-bias unit test (read-only audit) |
| `90f5ad8` | `c38fa85` | Week 8: seed_variance.py + verifier_neutral.py — two new GPU measurements |
| `9311a91` | `0c60d8c` | Week 8 prep: vocab_gap_reclassification.py — post-hoc split of the 7 FA cond-4 'unknown' rejections |
| `b250fd6` | `4a90db2` | Week 8 prep: paired_stats_ext.py — cond4-cond3 / cond3-cond2 tests + kept_token_fraction + closed-vocab check |
| `015b42d` | `283493e` | Week 8 prep: paired_stats.py — read-only significance tests / CIs over existing eval CSVs |
| `567f91b` | `f8eb8f2` | Week 7 follow-up: persist Task-9 translation-selfcheck litmus + fix two CLAUDE.md labels |
| `1a1ec8d` | `209617c` | Week 7: Hunyuan3D-2mini external benchmark — software mesh renderer, 20-item sweep, neutral-render CLIP/ImageReward comparison |
| `1d90f1c` | `7eb8cd5` | Week 6-7: CLIP Score / ImageReward evaluation pipeline + held-out ablation analysis |
| `c741d5d` | `6a6b742` | Week 6: Patch #11 fa->en eval — binary-identity verifier redesign + fa/en sweep |
| `0789397` | `60c0877` | Week 5 follow-up: closed-form identity question to reduce verifier flakiness |
| `69d250f` | `1a4d839` | Week 5: MLLM Verifier (Patch #9) — decomposed identity/attribute checks, reject/regenerate loop (max 2 iters), unknown-object fallback fix |
| `99b9f82` | `6355028` | Week 4: Sparse Conditioning (Patch #2) — mask rembg background patch tokens out of the TripoSR triplane-decoder cross-attention. |
| `08ad578` | `b9e6739` | Week 3: LLM prompt refiner (Patch #3) — two-stage fa->en translate+enrich, repetition_penalty fix, --use-refiner flag (default off, byte-identical regression verified). Persian vocabulary gap documented, deferred to Patch #11. |
| `454bb8e` | `3c07aff` | Week 2 audit follow-up: document VRAM margin stability; correct the Hunyuan3D mesh-cleanup fix (needs libopengl0, not libgl1; sudo install deferred to the user / week 7) |
| `f8fab7a` | `a4f8eaa` | Week 2 audit: doc corrections + hunyuan3d smoke-test findings |
| `2287cca` | `83e567d` | Week 2: wire stages (2)->(5) into a no-patch baseline pipeline |
| `265420a` | `e9a85e8` | Add fixed seed (42) for Hunyuan3D-2mini determinism, verified via byte-identical mesh output across 3 runs |
| `74c8d4a` | `eab249e` | Week 1: local environment setup and pipeline smoke tests |

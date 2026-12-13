# Text-to-3D on a 6 GB GPU

Research code for a master's thesis (Iran University of Science and Technology) on generating 3D models from a text prompt, in Persian or English, using LLM and multimodal-LLM components on a single GTX 1660 Ti (6 GB VRAM, WSL2, Ubuntu 22.04). Working title: "3D model generation from user text input using large language models".

**Status: frozen.** The experiments are finished. This repository is a record of them, not a maintained library, and it was only ever run on the hardware above. Development used AI coding assistants (Claude Code and GitHub Copilot) under the author's direction; CLAUDE.md holds their working notes.

## Pipeline

1. Prompt refinement: Qwen3-1.7B (literal translation for Persian, then enrichment)
2. Text-to-image: SD-Turbo
3. Background removal: rembg (u2net)
4. Image-to-3D: TripoSR, optionally with sparse conditioning (background patch tokens masked out of cross-attention)
5. Six colour renders (azimuth 0 to 300 degrees) from TripoSR's own volume renderer
6. Inspector: LLaVA-OneVision-0.5B compares a 2x3 montage of the renders with the user's original prompt; on rejection the pipeline regenerates once (two attempts at most)

Ablation conditions are cumulative: C1 baseline, C2 + refiner, C3 + sparse conditioning, C4 + inspector loop. No sparse-only or inspector-only condition was run.

Hunyuan3D-2mini is used only as an external benchmark, not as part of the pipeline. To compare both backbones fairly, pipeline/render/render_mesh_views.py renders meshes with a numpy-only software rasteriser (no OpenGL), with identical cameras and a neutral grey material.

## Contents

- pipeline/: stage implementations
- scripts/: baseline runner (scripts/run_baseline.py) and evaluation scripts (scripts/eval/)
- experiments/: litmus tests and unit tests (mask alignment, renderer reference)
- patches/: the sparse-conditioning patch against TripoSR
- docs/evidence/: result tables behind the thesis numbers
- docs/ERRATA.md and docs/COMMIT_MAP.md: corrections to older notes, and original-to-public commit hashes
- MODELS.md: every model, its source, revision and checksum
- CLAUDE.md: detailed engineering notes written during the work

## Not included

Model weights, generated results, meshes and virtual environments. Each stage runs in its own virtual environment under envs/, because their dependency pins conflict. MODELS.md lists the models and where to download them. results/ is empty by design.

## Reproducing

There is no one-command setup. Start with MODELS.md for the weights and CLAUDE.md for the environment layout and per-stage interpreters; `python scripts/run_baseline.py --help` lists the flags.

## Findings

Numbers are in docs/evidence. Comparisons use 20 held-out English prompts and seed 42 unless stated.

- Seed noise: the mean within-prompt standard deviation of the CLIP intent score is 0.047 (95% CI 0.035 to 0.061), and it varies about 17x across prompts. Single-seed differences near that size are not interpretable.
- Prompt refiner: no detectable effect on intent alignment (paired Wilcoxon p = 0.073).
- Sparse conditioning (training-free masking of background tokens): the intent score dropped by 0.061 against baseline (p = 0.001), which is comparable to seed noise. A threshold sweep from 0.0 to 0.4 did not change this.
- Inspector loop: it triggered on 7 of 20 prompts. Its apparent gain cannot be separated from regression to the mean at this sample size.
- Backbones: Hunyuan3D-2mini scored higher than TripoSR on neutral-render CLIP for 19 of 20 prompts (p about 4e-6), at about 36x the time (40.6 min vs 68 s). TripoSR meshes were watertight far more often (16 of 20 vs 4 of 20). Neither output is game-ready: no UVs or textures, very high face counts, zero-area faces.
- Small verifiers: LLaVA-OneVision-0.5B accepted two visibly degenerate meshes (a solid block as a "table", a tangle of rods as a "wrench"); Qwen2-VL-2B rejected both, and both human raters rejected the block. Qwen2-VL-2B was also stricter on acceptable meshes (30 wrong rejections against 15). Text-only self-checks of translations by Qwen3-1.7B and Qwen2-VL-2B answered yes to every case.
- Language: Persian and French inputs reached 10 of 20 inspector acceptances against 16 of 20 for English. The gap comes from the translation stage; rejections caused by real geometry problems were similar (English 4, Persian 3, French 5 of 20).

## Known issues

Older notes contain a few statements that were corrected later: see docs/ERRATA.md. Commit hashes in older documents belong to the private history: see docs/COMMIT_MAP.md.

## License and third-party models

The code in this repository is MIT licensed (LICENSE). Model weights are not redistributed and keep their own licenses; several are non-commercial or region-restricted, so read each model card before reusing them. The tokenizer and config files of LLaVA-OneVision under third_party/ are copied from the upstream model repository and keep its license.

## Citation

Hooman Hafezi, master's thesis, Iran University of Science and Technology. Full reference to be added after the defence.

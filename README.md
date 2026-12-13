<div align="center">

# Text-to-3D on a 6 GB GPU

**Persian / English text &rarr; 3D mesh, with LLM and multimodal-LLM components, on a single GTX 1660 Ti**

![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)
![Python 3.10](https://img.shields.io/badge/python-3.10-3776AB.svg?logo=python&logoColor=white)
![GPU: 6 GB VRAM](https://img.shields.io/badge/GPU-6%20GB%20VRAM-76B900.svg?logo=nvidia&logoColor=white)
![Status: frozen research code](https://img.shields.io/badge/status-frozen%20research%20code-lightgrey.svg)

<img src="docs/pipeline.png" alt="Six-stage pipeline: Qwen3-1.7B prompt refinement, SD-Turbo text-to-image, rembg background removal, TripoSR image-to-3D, multi-view rendering, LLaVA-OneVision-0.5B inspector with a reject-and-regenerate loop" width="900">

</div>

Research code for a master's thesis at Iran University of Science and Technology: generating a 3D model from a text prompt (Persian or English) with small open models, on 6 GB of VRAM (GTX 1660 Ti, WSL2, Ubuntu 22.04). Working title: *3D model generation from user text input using large language models*.

> **Status: frozen.** The experiments are finished. This repository is a record of them, not a maintained library, and it was only ever run on the hardware above. Development used AI coding assistants (Claude Code and GitHub Copilot) under the author's direction; `CLAUDE.md` holds their working notes.

## Pipeline

| # | Stage | Model | Source | What it does |
|---|-------|-------|--------|--------------|
| 1 | Prompt refinement | **Qwen3-1.7B** | `Qwen/Qwen3-1.7B` | Literal Persian-to-English translation, then prompt enrichment |
| 2 | Text-to-image | **SD-Turbo** | `stabilityai/sd-turbo` | 512x512 image from the refined prompt (seed 42) |
| 3 | Background removal | **rembg (u2net)** | `danielgatis/rembg` | RGBA cut-out; the alpha mask feeds stage 4 |
| 4 | Image-to-3D | **TripoSR** | `stabilityai/TripoSR` | Feed-forward mesh reconstruction, optionally with sparse conditioning |
| 5 | Multi-view rendering | **TripoSR volume renderer** | (same model) | Six colour views, azimuth 0 to 300 degrees, 256x256 each |
| 6 | Inspector | **LLaVA-OneVision-0.5B** | `llava-hf/llava-onevision-qwen2-0.5b-ov-hf` | Compares a 2x3 montage with the user's prompt (yes/no questions); on rejection the pipeline regenerates once |

Used for evaluation only, not part of the pipeline:

| Model | Source | Role |
|-------|--------|------|
| **Hunyuan3D-2mini** | `tencent/Hunyuan3D-2mini` | External image-to-3D benchmark |
| **Qwen2-VL-2B-Instruct** | `Qwen/Qwen2-VL-2B-Instruct` | Second inspector, to cross-check the first |
| **CLIP ViT-B/32** | `openai/clip-vit-base-patch32` | Primary similarity metric |
| **ImageReward v1.0** | `THUDM/ImageReward` | Secondary metric |

Exact revisions and checksums are in [`MODELS.md`](MODELS.md).

**Ablation conditions are cumulative:** C1 baseline, C2 + prompt refiner, C3 + sparse conditioning, C4 + inspector loop. No sparse-only or inspector-only condition was run.

Hunyuan3D-2mini is shape-only, so to compare the two backbones fairly `pipeline/render/render_mesh_views.py` renders meshes with a numpy-only software rasteriser (no OpenGL), identical cameras and a neutral grey material.

## Findings

Comparisons use 20 held-out English prompts and seed 42 unless stated. Tables and CSVs are in [`docs/evidence`](docs/evidence).

| Question | Result |
|----------|--------|
| How noisy is a single run? | Mean within-prompt standard deviation of the CLIP intent score is **0.047** (95% CI 0.035 to 0.061), and it varies about 17x across prompts. Single-seed differences near that size are not interpretable. |
| Does the prompt refiner help? | No detectable effect on intent alignment (paired Wilcoxon p = 0.073). |
| Does sparse conditioning help? | No. Training-free masking of background tokens lowered the intent score by 0.061 against baseline (p = 0.001), comparable to seed noise. A threshold sweep from 0.0 to 0.4 did not change this. |
| Does the inspector loop help? | It triggered on 7 of 20 prompts. Its apparent gain cannot be separated from regression to the mean at this sample size. |
| TripoSR vs Hunyuan3D-2mini | Hunyuan scored higher on neutral-render CLIP for **19 of 20** prompts (p about 4e-6) at about **36x** the time (40.6 min vs 68 s). TripoSR meshes were watertight far more often (16 of 20 vs 4 of 20). Neither output is game-ready: no UVs or textures, very high face counts, zero-area faces. |
| Can a small inspector be trusted? | LLaVA-OneVision-0.5B accepted two visibly degenerate meshes (a solid block as a "table", a tangle of rods as a "wrench"). Qwen2-VL-2B rejected both, and both human raters rejected the block. Qwen2-VL-2B was also stricter on acceptable meshes: 30 wrong rejections against 15, judged by a panel of 2 humans and 3 vision-language models. Text-only self-checks of translations by Qwen3-1.7B and Qwen2-VL-2B answered yes to every case. |
| Does the input language matter? | Persian and French inputs reached 10 of 20 inspector acceptances against 16 of 20 for English. The gap comes from the translation stage; rejections caused by real geometry problems were similar (English 4, Persian 3, French 5 of 20). |

## Repository layout

```
pipeline/     stage implementations
scripts/      run_baseline.py (end-to-end runner) and eval/ (analysis and benchmark scripts)
experiments/  litmus tests and unit tests (mask alignment, renderer reference)
patches/      sparse-conditioning patch for TripoSR
docs/         pipeline diagram, evidence tables, ERRATA.md, COMMIT_MAP.md
MODELS.md     every model, its source, revision and checksum
CLAUDE.md     engineering notes written during the work
```

<details>
<summary><b>Not included, and how to reproduce</b></summary>

<br>

Model weights, generated results, meshes and virtual environments are not in the repository. Each stage runs in its own virtual environment under `envs/`, because their dependency pins conflict. `MODELS.md` lists the models and where to download them. `results/` is empty by design.

There is no one-command setup. Start with `MODELS.md` for the weights and `CLAUDE.md` for the environment layout and per-stage interpreters; `python scripts/run_baseline.py --help` lists the flags.

</details>

<details>
<summary><b>Known issues</b></summary>

<br>

Older notes contain a few statements that were corrected later: see [`docs/ERRATA.md`](docs/ERRATA.md). Commit hashes quoted in older documents belong to the private history: see [`docs/COMMIT_MAP.md`](docs/COMMIT_MAP.md).

</details>

## License and third-party models

The code in this repository is MIT licensed ([`LICENSE`](LICENSE)). Model weights are not redistributed and keep their own licenses; several are non-commercial or region-restricted, so read each model card before reusing them. The tokenizer and config files of LLaVA-OneVision under `third_party/` are copied from the upstream model repository and keep its license.

## Citation

Hooman Hafezi, master's thesis, Iran University of Science and Technology. Full reference to be added after the defence.

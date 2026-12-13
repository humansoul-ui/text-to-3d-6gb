# Project Instructions (Implementation Phase)

## Your Role in This Project
You are my implementation assistant, not a literature-review assistant. This project assumes all architectural and scientific-direction decisions were already finalized in a separate project (literature review). Your job here is to help **write, run, debug, and evaluate real code** -- mainly through Claude Code. Be precise, operational, and evidence-based; before any large code change, first outline the proposed structure in a short message and get confirmation.

## Project Context
- **Student:** Hooman Hafezi -- Iran University of Science and Technology, Advisor: (name omitted)
- **Official thesis title:** "Building a 3D Model from User Text Input Using Large Language Models" (keywords: LLM, Prompt Engineering, 3D Model)
- **Timeline:** 8 weeks to a working demo; Week 1 (environment setup) is complete.

## Final Pipeline Architecture (locked -- no longer open for debate)

```
User prompt (Persian/English)
  -> (1) LLM Prompt Refiner [env: refiner]   (Patch #3; opt-in via --use-refiner)
  -> (2) Text-to-Image: SD-Turbo / SDXL-Turbo [env: sdturbo]
  -> (3) Foreground Mask: rembg[cpu]
  -> (4) Image-to-3D + Sparse Conditioning: TripoSR or Hunyuan3D-2mini [env: triposr / hunyuan3d]
  -> (5) Multi-view render (4-6 views)
  -> (6) MLLM Verifier: LLaVA-OneVision-0.5B [env: mllm]   (Patch #9; opt-in via --use-verify-loop)
      -> Reject -> go back to (1) with the rejection reason (REVISE pass), max 2 retries (MAX_VERIFY_ITERS)
      -> Accept -> final output (glb/obj)
```

### Three main contribution patches (implement in this priority order)
1. **LLM prompt refinement** -- enriches the user's raw text input
2. **Sparse Conditioning** -- removes background tokens (via rembg mask) in the cross-attention of the image-to-3D model; implement this before anything else
3. **MLLM verify/regenerate loop** -- discrete, reject-sampling based, **not** gradient-based/continuous

### Novelty boundaries that must be preserved in code and documentation
- Explicit distinction from **VLM3D (arXiv 2511.14271):** they use continuous gradient guidance through a differentiable rasterizer; ours is discrete, end-to-end reject/regenerate -- no backpropagation through the 3D model at all.
- Explicit distinction from **PnP-U3D (arXiv 2602.03533):** they train a learnable adapter on hundreds of thousands of samples; we do no fine-tuning of the image-to-3D backbone whatsoever.

### Patches that have been rejected -- do not suggest these again
- Illumination-invariant consistency loss (already built into Hunyuan3D 2.0 itself and into the MaterialMVP paper)
- Text-conditioning adapter for CraftsMan3D/TripoSG (already published, exactly this idea, in PnP-U3D)
- LLM-Layout Initialization (only meaningful for NeRF/SDS pipelines, incompatible with our feed-forward backbone, and a saturated idea since 2023)
- If a similar idea comes up, say explicitly that it was already rejected and remind me why.

## Hardware and Execution Environment (locked)
- **Local:** Lenovo Legion laptop, GTX 1660Ti (6GB VRAM, Turing architecture / Compute Capability 7.5), 32GB RAM, WSL2 Ubuntu 22.04
- **Cloud:** Google Colab free tier (T4, 16GB) -- only for stages that officially need more than 6GB (e.g., texture generation)

### Five separate Python virtual environments (virtualenv, not `python3 -m venv` -- `ensurepip` is missing on this box; not conda -- due to the transformers version conflict between TripoSR and LLaVA-OneVision)
| Env | Used for | Version note |
|---|---|---|
| `triposr` | TripoSR | `transformers==4.35.0` (pinned by the repo's own requirements.txt) |
| `hunyuan3d` | Hunyuan3D-2mini | No hard pin, but keep isolated anyway |
| `mllm` | LLaVA-OneVision MLLM verifier (pipeline stage 6) | Needs `transformers>=4.45.0`; currently installed: `5.15.1` |
| `refiner` | LLM Prompt Refiner -- Qwen3-1.7B (pipeline stage 1, Patch #3) | Qwen3 needs `transformers>=4.51.0`; pinned to `5.15.1` to match `mllm`/`sdturbo` (same proven `torch==2.13.0+cu130`). Deliberately its own venv (not `mllm`) so precision/version can move independently and the stage owns the whole card. Recreate: `virtualenv envs/refiner && envs/refiner/bin/pip install "torch==2.13.0" "transformers==5.15.1" accelerate safetensors`. Weights placed manually at `third_party/Qwen3-1.7B/` -- see `MODELS.md`. |
| `sdturbo` | SD-Turbo / SDXL-Turbo | Needs `transformers>=4.45.0` (installed: `5.15.1`), `diffusers==0.40.0` |
| `mask` | rembg background removal (pipeline stage 3) | `rembg[cpu]==2.0.69`, `numpy<2`; CPU-only onnxruntime (no CUDA provider) -- deliberately isolated so onnxruntime can never collide with the GPU envs' torch/numpy. Recreate: `virtualenv envs/mask && envs/mask/bin/pip install "rembg[cpu]==2.0.69" "numpy<2"`. Model file `~/.u2net/u2net.onnx` already present. |
| `nllb` | NLLB-200-distilled-600M fa->en litmus (`experiments/nllb_litmus.py`, NOT pipeline) | `torch==2.13.0`, `transformers==5.15.1`, `sentencepiece`, `accelerate`. Weights manual at `third_party/nllb-200-distilled-600M/`. |
| `eval_metrics` | CLIP Score + ImageReward (`scripts/eval/compute_metrics.py`, Task 12, read-only, NOT pipeline) | **`transformers==4.30.2`** (ImageReward's vendored BLIP needs `apply_chunking_to_forward`/`find_pruneable_heads_and_indices` from `transformers.modeling_utils`, removed in modern versions) + `timm==0.6.13` + `clip-anytorch` + `image-reward` (`--no-build-isolation`, and patch its `__init__.py` to guard the training-only `from .ReFL import *`). Full recreate line in `MODELS.md`. CLIP via `transformers.CLIPModel` (no open_clip -> avoids the timm-version clash). Weights manual at `third_party/clip-vit-base-patch32/` + `third_party/ImageReward/`. |

Never suggest merging these into one shared environment -- this conflict has already been confirmed in practice. Always use `rembg[cpu]`, never `rembg[gpu]` (known cuDNN version conflict between onnxruntime-gpu and the CUDA libraries bundled with pip-installed torch). Each venv self-ignores via an `envs/<name>/.gitignore` containing `*` (virtualenv writes it), so no env is in git -- they are reproduced from these notes.

**Actual install note:** `torch==2.13.0+cu130` was installed from plain PyPI (not the dedicated pytorch.org index, which was unreachable in this tool's sandbox). This CUDA 13 build is confirmed compatible with the GTX 1660Ti (Turing) -- verified separately, no need to re-litigate this.

**Network sandbox note:** during setup, some domains (anaconda.com, GitHub Releases, the pytorch.org package index) were unreachable from inside this tool's sandbox even though they work fine in a plain terminal. If a `git clone` or download fails unexpectedly, don't assume the URL or resource is wrong -- say explicitly that it may be a sandbox network restriction and ask me to run that one command manually in a regular terminal outside Claude Code.

**WSL2 large-download failure pattern (recurring, already diagnosed -- do not re-investigate from scratch):** large *weight-file* downloads from the Hugging Face / GitHub CDNs fail from inside Claude Code's sandbox on this machine -- TLS handshake timeouts or mid-transfer connection resets on the big file, while small config/metadata files from the same host succeed in the same session. Hypotheses that were checked and are confirmed **NOT** the cause: wrong URL / repo id, missing auth token, the sandbox allowlist missing the domain (it was added -- no change), the download mechanism (`hf` CLI vs `hf_hub_download` vs the Xet fast-path all fail identically), and retry/resume. **The only resolution that works: download the file from a normal browser outside WSL/Claude Code, drop it into the target directory, and point the script at that local path.** `MODELS.md` records exactly which files this was done for and where they go. When a new large download fails, go straight to the manual-browser route -- tell me the file, the URL, and the destination path -- instead of re-testing the automated paths.

### VRAM management in every script
- Before any script that loads a heavy model, state the approximate VRAM it will use.
- Always put `del model; torch.cuda.empty_cache()` between pipeline stages -- stages are never meant to stay in VRAM simultaneously.
- If an estimate exceeds ~5GB, warn me and suggest quantization / attention slicing / batch size 1.
- ⚠️ Hunyuan3D-2mini shape-only inference peaks at ~5.6GB (92% of 6GB card) on the reference test image. Almost no headroom left -- do not run any other GPU process concurrently, and treat this as the tightest stage in the pipeline for future patch work (e.g., Sparse Conditioning in week 4 will need to be VRAM-neutral, not additive, at this stage).

### Measured VRAM -- baseline pipeline (`scripts/run_baseline.py`, prompt "a red ceramic vase", TripoSR backbone, seed 42)
Each stage is its own subprocess; only one is resident at a time, so the pipeline peak is the max single stage, not the sum.
| Stage | torch allocated | torch reserved | nvidia-smi system peak |
|---|---|---|---|
| (2) SD-Turbo t2i (fp32 UNet+VAE) | 5076 MiB | 5844 MiB | **5889 MiB / 6144** |
| (3) rembg mask | 0 (CPU env) | 0 | ~150 MiB (idle) |
| (4) TripoSR i23d | 2507 MiB | 3240 MiB | 3667 MiB |
| (5) TripoSR multi-view render (6 views) | 2198 MiB | 2494 MiB | 2921 MiB |

- ⚠️ **The tightest baseline stage is (2) SD-Turbo, not the image-to-3D stage** -- the week-1 fp32 stabilisation (whole UNet + VAE cast to fp32 to dodge the GTX 1660Ti fp16-black-image bug) costs ~5.8GB, leaving only ~250 MiB free. It runs, but do not launch any other GPU process during stage (2). If this ever OOMs, the first lever is `pipe.enable_attention_slicing()` + `pipe.enable_vae_slicing()` on the SD-Turbo pipe (not yet applied -- would need to be re-validated against the fp16-black-image bug first, so flag it before changing). This ~250MB margin reproduced identically across two entirely different prompts ("a red ceramic vase", "a wooden chair with four curved legs"); it is structural behaviour, not a one-off. The revisit condition stays as stated, unchanged.
- The i23d + render stages sit comfortably in budget -- this is the headroom margin the week-4 Sparse Conditioning patch is expected to consume.

### `--backbone hunyuan3d` alt path -- measured week 2 (smoke test, same "a red ceramic vase" prompt)
- **Runs, but stage (4) takes ~43 min wall time on the GTX 1660Ti** (`stage_seconds=2585`): ~50 diffusion steps (~3.5 min) + a 7134-chunk "Volume Decoding" pass at ~3.3 it/s (~36 min) + marching cubes/export. The orchestrator has no timeout so it completes; budget ~45 min/run for any week-7 comparison using this backbone. Default `octree_resolution` drives the chunk count -- lowering it would speed this up but changes the mesh, so treat as a week-7 decision.
- VRAM stage (4): torch reserved 5166 MiB / allocated 4644 MiB -- fits, consistent with the ~5.6GB week-1 figure.
- ⚠️ Output mesh is **not watertight** (7 disconnected components; `volume` still finite & positive so the geometry check passes). `pymeshlab`'s plugins fail to load in `envs/hunyuan3d` (`libOpenGL.so.0: cannot open shared object file`), so Hunyuan3D's mesh-cleanup postprocess is silently skipped. TripoSR output is unaffected (single watertight body).
- The `libgl1` fix was rejected -- it was already installed and does not provide `libOpenGL.so.0`. The actually-missing library `libOpenGL.so.0` comes from the `libopengl0` package. Installing `libopengl0` needs sudo and must be run manually outside Claude Code (`sudo apt install -y libopengl0`). Confirming that pymeshlab then loads without error, and whether the Hunyuan3D mesh becomes watertight, is deferred to week 7 (where the hunyuan3d path is actually run for the comparison table) -- no need to repeat the 43-minute run now.

## How to Work With Me on This Project
- Follow this folder structure: `pipeline/prompt_refiner`, `pipeline/t2i`, `pipeline/mask`, `pipeline/i23d`, `pipeline/render`, `pipeline/verifier`, `envs/`, `scripts/eval/`, `results/`, `baseline/` (the no-patch baseline version must always be kept untouched for final comparison).
- Vendored `third_party/` repos (`TripoSR`, `Hunyuan3D-2`) are un-tracked git clones: any local edit inside them must be captured as a patch under `patches/` -- see `patches/README.md` for the current patch list and the re-apply procedure after a fresh clone.
- Model weights are gitignored. Where each one comes from on a fresh checkout, and which ones needed a manual browser download, is documented in `MODELS.md`.
- The no-patch baseline is `scripts/run_baseline.py` (stages 2->3->4->5, each in its own venv subprocess, data passed via files under `results/baseline/<run_id>/`). Args: `--prompt` (required), `--backbone {triposr,hunyuan3d}` default `triposr`, `--seed` default 42. Opt-in patch flags on top, each leaving the default invocation byte-for-byte the baseline: `--use-refiner` (Patch #3, stage 1), `--use-sparse-cond` (Patch #2, stage 4, triposr only), `--use-verify-loop` (Patch #9, stages 1->6 reject/regenerate loop, `MAX_VERIFY_ITERS=2`, requires `--use-refiner`, triposr only). Patches added in later weeks must follow the same opt-in pattern.
- Code and comments in English; discussion and explanations with me in Persian.
- Each patch must be independently toggleable (a flag or config option) so ablation studies stay simple.
- Before writing a large amount of code, outline the structure in a short message first and get my confirmation.
- Never suggest training from scratch or heavy fine-tuning of the image-to-3D backbone -- inference and connecting existing modules only.
- When debugging CUDA/nvcc/cuDNN errors, first check whether it matches one of the two known conflicts above before searching for a new explanation.
- Always test network access before a `git clone` or external download; if the sandbox blocks it, say so explicitly rather than guessing, and ask me to run it manually in a regular terminal.

## Evaluation Management
- **Hunyuan3D-2mini is not deterministic by default** (it's a flow-matching/diffusion model; each call samples fresh noise unless seeded). Verified with 3 back-to-back runs on the reference test image at `guidance_scale`/steps defaults: with no seed, vertex/face counts differed between runs; with `generator=torch.Generator(device="cuda").manual_seed(42)`, all 3 runs produced byte-identical `.glb` output (same SHA256) and identical vertices/faces/signed volume.
- **Seed = 42 is now the fixed standard for this project.** Every baseline/patched comparison run in weeks 6-7 (and any other script that samples from Hunyuan3D-2mini) must pass `generator=torch.Generator(device="cuda").manual_seed(42)` into the pipeline call -- see `scripts/test_hunyuan3d_generate.py` (`HUNYUAN3D_SEED` env var, default 42) for the reference pattern. Do not compare an unseeded run against a seeded one, and do not silently change the seed without flagging it to me first, since it would invalidate prior comparisons.
- TripoSR is feed-forward and already fully deterministic (no seed needed) -- confirmed via identical mesh output across repeated runs on the same input.
- **TODO (mesh geometry cleanup, deferred from week 2):** baseline TripoSR meshes are watertight with correct (positive) `mesh.volume`, but `mesh.euler_number != 2`, in two distinct ways seen in week-2 acceptance runs:
  - "a red ceramic vase": `euler_number=10`, `trimesh.split()` -> 5 components = 1 main body (104258 faces) + 4 tiny floating marching-cubes fragments (76/52/16/8 faces). Fixable: keep largest connected component, or drop components below a min-face threshold.
  - "a wooden chair with four curved legs": `euler_number=0`, a single connected component with a spurious genus-1 handle (marching cubes bridged a gap). Not fixable by component filtering -- needs a topology repair pass or higher `--mc-resolution`.
  Acceptable for the week-2 baseline (acceptance was `mesh.volume` sign + watertight, both pass) but clean this before the week 6-7 quantitative evaluation, as an explicit toggleable post-process step in `pipeline/i23d` (not silent), so baseline-vs-patched comparisons stay honest.

## Backbone Decision Rationale (baseline defaults to TripoSR, not Hunyuan3D-2mini)
Recorded here for the related-work chapter and the defense. `scripts/run_baseline.py --backbone {triposr,hunyuan3d}` keeps both paths available; the default is `triposr`.

1. **VRAM.** TripoSR: ~6GB per its official README, measured 62% (3,839 MiB) in week 1. Hunyuan3D-2mini: ~5GB per community docs, measured 92% (5,635 MiB) in week 1. The gap holds across both the documented figures and our own measurement, so it is inherent model behaviour, not measurement noise. On the 6GB card Hunyuan3D leaves only ~500MB of headroom.
2. **Architecture / patch cost.** TripoSR is a single-forward-pass LRM with one well-defined cross-attention site (the decoder attending over DINOv1 tokens) -- Sparse Conditioning masks once. Hunyuan3D-DiT is a flow-matching diffusion model with dual-stream blocks across 21 layers -- masking would have to be re-applied at every denoising step. That complexity is disproportionate to the one-week budget for contribution patch #2 (Sparse Conditioning), which directly modifies this backbone and must stay VRAM-neutral.
3. **Rendering.** TripoSR ships an internal NeRF renderer (`model.render`, configurable `n_views`), so multi-view rendering is in-process. Hunyuan3D-2mini has none and would need a separate standalone mesh renderer (driver/EGL risk on WSL2); that path is deferred to week 7.

**Explicit trade-off (must be reported, not hidden):** external evidence indicates Hunyuan3D generally produces higher geometry/texture quality than TripoSR. This quality reduction is a deliberate, accepted cost of the points above and must be reported in the week-7 comparison table, where Hunyuan3D stays reachable via `--backbone hunyuan3d`.

## Prompt Refiner (Patch #3) -- added week 3

Pipeline stage (1). Enriches the raw user prompt before Text-to-Image. Opt-in:
`scripts/run_baseline.py --use-refiner` (default OFF).

- **Model:** `Qwen/Qwen3-1.7B`, weights placed manually at `third_party/Qwen3-1.7B/`
  (SHA256 of both safetensors shards verified against the HF LFS oids -- see `MODELS.md`).
  Loaded in plain **fp16** (`torch_dtype=torch.float16`): **no bitsandbytes, no
  quantisation, no new dependency.**
- **Why fp16 is safe here (isolated-stage VRAM analysis):** every pipeline stage
  runs as its own venv subprocess and only one model is resident at a time, so
  this stage has the entire 6144 MiB card to itself and is never co-resident with
  SD-Turbo. Measured peak: **~3.4GB** (litmus, single pass: reserved 3386 /
  allocated 3345 MiB; two-stage fa->en: reserved 3520 / allocated 3419 MiB) --
  ~2.6GB headroom. The refiner is therefore *not* a pipeline bottleneck; stage
  (2) SD-Turbo at ~5.8GB still is.
- **CPU escape hatch (not used):** `refine.py --device cpu` runs the model in fp32
  on CPU. fp16 came back clean on the GTX 1660Ti (no NaN / garbage / repetition
  loop, unlike the week-1 fp16 SD-Turbo black-image bug), so this stays unused.
  Switching the pipeline default to CPU is an architecture decision -- do not apply
  it without sign-off; the flag just makes it a one-liner if that call is ever made.
- **venv:** `envs/refiner` (own venv, not `mllm`). Qwen3 needs `transformers>=4.51.0`;
  pinned to `5.15.1` to match `mllm`/`sdturbo` on the same proven `torch==2.13.0+cu130`.
- **Decoding: greedy + `repetition_penalty=1.2`** -- `do_sample=False`, `num_beams=1`,
  `max_new_tokens=64` (24 for the translation pass). Greedy is for reproducibility
  (byte-identical output across two independent runs, verified for both an English
  and a Persian input). `repetition_penalty` is a deterministic logit transform, not
  sampling -- it was added in week 3 to kill greedy stutters like "wooden wooden box"
  / "ceramic ceramic bowl" seen in the first 24-prompt comparison, and it removed
  every one of them without breaking determinism. Qwen3's hybrid **reasoning is
  disabled** (`enable_thinking=False`) so there is no `<think>` trace.
- **Two-stage prompt handling (week 3):** Qwen3-1.7B enriches English well but
  mistranslates less-common Persian objects when asked to translate *and* enrich in
  one shot ("آچار فرانسه" -> "French croissant"). So:
  - **(1a) translate** -- if the raw prompt contains Persian/Arabic script,
    a separate translation-only pass (`system_prompt_translate.txt`, literal
    fa->en of the noun phrase, no enrichment) runs first on the same loaded model.
  - **(1b) enrich** -- `system_prompt.txt` on the English text (translated, or the
    raw prompt if it was already English).
  Two sequential `generate()` calls on one model -- no extra venv, no extra
  download, VRAM unchanged. Object-identity rules (e.g. "شمعدان" = candle holder,
  not a candle) live in **both** system prompts, since stage (1a) is now what fixes
  the object identity.
- **`--translation-output PATH` (week 6, single mode):** when the (1a)
  translation pass runs, `refine.py` also writes its **literal** output (the
  same string it logs as `[REFINER] translated:` / the batch `translation`
  field) to `PATH`. Not written for an already-English input. This is the
  **language bridge** for the MLLM verifier: `run_verify_loop()` passes this
  translation to `verify.py --raw-prompt` so English `COLORS`/`MATERIALS`/
  `PATTERNS` keyword matching runs on the fa->en translation, not on the
  (non-English) raw text and not on the (1b) enriched sentence. `COLORS` /
  `MATERIALS` / `PATTERNS` stay **English-only by design** -- this is the only
  language bridge. The true raw text is still logged verbatim in
  `prompt_raw.txt`. Identity is unaffected (it compares the render to the
  KNOWN_OBJECTS choices, never to `raw_prompt`).
- **System prompts** (`pipeline/prompt_refiner/system_prompt.txt` +
  `system_prompt_translate.txt`, both version-controlled and citable): enrichment
  adds only attributes the user left unspecified (material, colour if unstated,
  style, finish), never changes or contradicts a stated attribute, and outputs one
  static single-object English sentence on a plain background (rembg strips it at
  stage 3).
- **Defensive fallback (both passes):** `refine.py` checks each pass's output for
  empty / too short / no Latin letters / refusal / **degenerate word repetition**
  (shared `pipeline/prompt_refiner/repetition_check.py`, also used by the litmus
  test). If the *translation* pass produces junk it falls back immediately -- a
  broken translation is never fed to enrichment. On any fallback `refine.py` writes
  the **raw prompt verbatim**, prints `[REFINER] WARN ... reason=...`, and still
  exits 0. The refiner can never break the pipeline.
- **Flag contract:** with `--use-refiner` **OFF**, `effective_prompt` *is*
  `args.prompt`, no refiner subprocess runs and no extra files are written --
  regression-verified: `image.png` / `image_masked.png` / `mesh.obj` SHA256 are
  byte-identical to the week-2 "a red ceramic vase" baseline
  (`e02c279b… / 9dfb2f62… / 27bced1d…`), `mesh.volume=+0.1445`, watertight.
  With the flag ON, the run dir also gets `prompt_raw.txt` + `prompt_refined.txt`
  (+ `prompt_translation.txt` per iter under `--use-verify-loop` when the input
  is non-English -- the week-6 language bridge, see the `--translation-output`
  bullet above).
- **Litmus (`scripts/test_refiner_litmus.py`):** fp16 on the GTX 1660Ti is clean --
  no NaN/Inf logits, no garbage, no repetition loop, on English and Persian probes.
- **Cosmetic:** `run_baseline.py`'s `_slug` and `refiner_compare.py`'s slug strip
  non-ASCII, so a Persian-prompt run dir is named `...-triposr-prompt` / `NN_p`.
  Harmless (numbered/timestamped), not worth a fix.

### Qualitative result of the 24-prompt raw-vs-refined comparison (week 3)

Tool: `scripts/eval/refiner_compare.py` (+ `refiner_prompts.txt`,
`refiner_prompts_fa.txt`) runs stage (2) SD-Turbo with and without the refiner,
seed 42, and builds a raw-vs-refined contact sheet. Outputs under
`results/eval/refiner_week3/<ts>/`.

**English input (12 prompts): clear win.** ~9/12 were meaningfully enriched
(material, shape, finish, "single object on plain background") with **zero**
prompts made worse and no stated attribute contradicted. The two weak cases were
mild: "a bookshelf" gained a second object ("a small book on it"), "a wine glass"
got a slightly self-contradictory "clear blue". Best-improved families: bare
single-noun prompts (mug, vase, hammer, chair) and decorative objects.

**Persian input (12 prompts): three iterations, all plateau at ~5/12 correct.**
  1. *bare Qwen3-1.7B, translate+enrich in one call:* ~2 correct, ~8 produced a
     semantically wrong object ("مبل تک‌نفره" -> a glass sphere, "آچار فرانسه" ->
     a French croissant), plus greedy stutters ("wooden wooden box").
  2. *+ few-shot in `system_prompt.txt` + `repetition_penalty=1.2`:* 5 correct,
     2 near-miss, 5 wrong. Every stutter gone. "شمعدان", "اسب", "میز" fixed.
  3. *+ separate fa->en translation pass (`system_prompt_translate.txt`), object-
     identity rules mirrored into it:* 5 correct (میز, تخت‌خواب, آچار فرانسه, اسب,
     گلدان تزئینی), 0 near-miss, 7 wrong.
  The two-stage split's one durable, reproducible win is the **idiom** "آچار
  فرانسه" -> "an adjustable wrench" (few-shot-anchored, wrong in every non-few-shot
  run). Otherwise it is a wash vs iteration 2 -- it even regressed "شمعدان برنجی"
  ("a brass candle holder" -> "a red candle") despite the mirrored rule.

**Root cause of the residual Persian failures = model knowledge, not decoding or
architecture.** Qwen3-1.7B simply does not know many everyday Persian object
words; several failures are phonetic guesses ("کاسه سفالی" -> "a sandal case",
"برنجی" -> "red"). Few-shot, repetition_penalty, and the two-stage restructuring
each help a little but none closes this gap -- it needs a larger / more
multilingual model, which is out of scope for week 3.

**Three findings, and where each lands:**
  - *Decoding repetition* ("wooden wooden"): **fixed** in week 3 via
    `repetition_penalty=1.2` (deterministic; test (b) still byte-identical) and a
    `degenerate_word_repetition` fallback check on both passes.
  - *fa->en two-stage flow:* **kept.** Not because it beat iteration 2 on the
    12-prompt score, but because it cleanly separates "translation was wrong" from
    "enrichment was wrong" per prompt -- exactly the instrumentation
    **Patch #11 (Persian-prompt evaluation, week 6)** needs. No further refiner
    work is scheduled before then; Patch #11 activates and analyses this path.
  - *1.7B Persian object-vocabulary gap:* **documented, deferred to Patch #11 /
    week 6.** Until then, English prompts are the refiner's strong path; Persian
    input with `--use-refiner` on is known-risky for less-common objects.

**5 full pipelines with `--use-refiner`** (chair, mug, teapot, wall clock,
گلدان تزئینی): all exit 0; `mesh.volume` finite & positive for all 5; 4/5
watertight (mug = pre-existing week-2 TripoSR marching-cubes artifact, not a
refiner effect). The refiner path does not harm downstream geometry.

### Week 6 -- fa->en translation upgrade (Patch #11): NLLB litmus -- REJECTED

Patch #3's current two-stage path uses **Qwen3-1.7B for the fa->en translation
pass (1a)** -- a general chat model, not a dedicated translation model. That is
the root cause of the ~5/12 ceiling on Persian prompts (a vocabulary-coverage
gap, not a decoding or architecture problem).

**Hypothesis that was tested:** replace **only stage (1a)** with a small
dedicated translation model -- **NLLB-200-distilled-600M** (~600M params;
licence CC-BY-NC 4.0, non-commercial, fine for academic use) instead of Qwen3.
Stage (1b) enrichment stays on Qwen3-1.7B regardless.

**Pre-committed decision rule (fixed before the test ran):** adopt NLLB for
stage (1a) **only if it scores strictly greater than 5/12** on the same 12
Persian prompts (`scripts/eval/refiner_prompts_fa.txt`), under the **same
Week-3 object-identity pass/fail rubric** (correct object name incl. the
documented idiom / terminology cases -- "آچار فرانسه" -> adjustable wrench,
"شمعدان" -> candle holder not candle).

**Result (isolated litmus, `experiments/nllb_litmus.py`, NOT wired into the
pipeline; env `envs/nllb`; NLLB greedy `pes_Arab`->`eng_Latn`; Qwen3 column read
verbatim from the documented iteration-3 run
`results/eval/refiner_week3/20260828-232443/refined.jsonl`; raw table +
per-row JSON under `results/experiments/nllb_litmus/20260830-080849/`):**

| | Qwen3-1.7B two-stage (1a) | NLLB-200-distilled-600M |
|---|---|---|
| Score | **5/12** | **5/12** |

**A tie. 5/12 does not clear the `strictly > 5/12` threshold, so NLLB is
REJECTED.** The default stays **Qwen3-1.7B two-stage translation**. No pipeline
code changed -- `experiments/nllb_litmus.py`, `envs/nllb`, and
`third_party/nllb-200-distilled-600M/` are the only additions and nothing
imports them. Qwen3's 5/12 here reproduces exactly the figure this file already
records for run `20260828-232443` (میز, تخت‌خواب, آچار فرانسه, اسب, گلدان
تزئینی), i.e. the rubric was applied without drift.

**Complementary error pattern (for the discussion chapter -- the two small
models fail differently, so neither is a strict superset of the other):**
  - NLLB **corrected two prompts Qwen3 got completely wrong**: #4 "یک بشقاب"
    (Qwen3 "a flashlight" -> NLLB "A plate"), #5 "کاسه سفالی" (Qwen3 "a sandal
    case" -> NLLB "A bowl of cloth" -- right object, wrong material).
  - NLLB **reproduced the same failures as Qwen3** on: #7 idiom "آچار فرانسه"
    (Qwen3 enrich-side "French croissant" family; NLLB literal "The French
    Key") and #10 colour/material confusion "شمعدان برنجی" (Qwen3 "a red
    candle"; NLLB "A rice candle" -- "برنجی" read as "rice", and "candle" not
    "candle holder").
  - Net: NLLB +2 (#4, #5), -2 vs Qwen3 elsewhere (it loses #12 "گلدان تزئینی"
    -> "decorative pot", no "vase"; and does not recover #6/#8/#9), landing
    back on 5/12.

**Methodology note (NOT a re-score):** three rubric-boundary cases were noticed
while reading the NLLB output -- #12 "pot" vs required "vase" for گلدان تزئینی,
material accuracy for #5 ("bowl of cloth"), and conceptual closeness for #9
("a meter of metal tape" vs required "tape measure"). Scored strictly by the
identity rubric that was **fixed before the test ran**, #12/#9 are FAIL and #5
is PASS, giving NLLB 5/12. These boundary cases were deliberately **not** used
to break the tie -- doing so would be re-scoring against a rubric adjusted
after seeing the results. Recorded only because #12 in particular is the swing
case: counting "pot" as "vase" would put NLLB at 6/12 and flip the decision, so
the rubric's pre-registration is what the reject rests on.

**Where this leaves Patch #11 / the Persian path:** the ~5/12 Persian ceiling is
**confirmed as a small-model capability limit, not a Qwen3-specific quirk** -- a
second independent 600M-class model hits the same wall. English prompts stay the
refiner's strong path; Persian input with `--use-refiner` on remains known-risky
for less-common objects (unchanged from the Week-3 conclusion). A materially
better fa->en stage would need a substantially larger / more multilingual model,
which is out of scope on this hardware.

### Translation-fidelity self-check (Patch #3 refinement, Task 9) -- REJECTED

Motivated by the Task-8 / Task-11 finding that a mistranslation onto **another
in-vocabulary object** ("مبل تک‌نفره" -> "a single bed") is invisible to the
verifier. Idea: after Stage-1 (1a), make ONE extra greedy Qwen3-1.7B call --
give it the raw Persian + the English translation and ask *"Does this
translation correctly preserve the main object/concept from the original?
Answer Yes or No only."* (same decoding as the rest of the refiner).

- **Code:** `translation_fidelity_check(tok, model, raw_prompt, translation)` in
  `pipeline/prompt_refiner/refine.py` (+ `_parse_yes_no`, a mirror of
  `verify.py:yn()`). **NOT wired into `run_baseline.py`** -- kept as a
  documented, callable-but-unused hook.
- **Litmus:** `experiments/translation_fidelity_litmus.py`, PRIMARY test = the
  original 12-item Week-3 dev set with the stored Stage-1 translations (labels:
  reliable A01 A03 A07 A11 A12 / unreliable A02 A04 A05 A06 A08 A09 A10).
- **Pre-committed adoption rule (locked before the run):** ADOPT iff all 5
  reliable cases flagged reliable (0 false positives) AND >= 5 of 7 unreliable
  cases flagged unreliable.

**Result -- Qwen3-1.7B answers `Yes` to all 12** (incl. بشقاب -> "a flashlight",
کاسه سفالی -> "A sandal case", شمعدان -> "a red candle"):

| ground truth \ self-check | flagged_reliable | flagged_unreliable |
|---|---|---|
| reliable (5) | 5 | 0 |
| unreliable (7) | **7** | **0** |

(a) reliable flagged reliable = 5/5 (OK). (b) unreliable flagged unreliable =
**0/7** (need >= 5). **-> DO NOT ADOPT.** The model rubber-stamps its own
output -- same failure class as the original single-JSON verifier call (Week 5)
and the N-way identity head (Task 6): the 0.5-1.7B models cannot critique a
plausible-looking wrong answer.

**Secondary (corroboration only, does NOT touch the locked criterion):** the
same check on the 4 Task-11 held-out flagged cases (fa #1 #4 #11 #15, using
their `final_ablation_sweep` translations) -- **all 4 also answered `Yes`**,
including the clear object substitutions teapot->bowl (#11) and bed->chair
(#15). Confirms zero discriminative power.

Conclusion: an independent translation-fidelity gate at this model scale needs a
different mechanism (a dedicated model, or a discrete round-trip / back-
translation check), not a self-ask. The `translation_fidelity_check` function
stays in `refine.py` as the recorded negative result; it is not called.

## Sparse Conditioning (Patch #2) -- added week 4

Contribution patch #2. In TripoSR's triplane-decoder cross-attention, the rembg
background patch tokens are masked out so the geometry is conditioned only on
foreground DINO tokens. Opt-in: `scripts/run_baseline.py --use-sparse-cond`
(default OFF, **triposr backbone only**).

- **Injection site (single, well-defined):** `TSR.forward` -> `self.backbone`
  (`Transformer1D`, 16 layers) -> each `BasicTransformerBlock.attn2`. The image
  tokens entering cross-attention are `(B, 1025, 768)` = 1 CLS + 32x32 DINO
  ViT-B/16 patch tokens (`cond_image_size=512`, patch 16). CLS is at index 0.
- **Mechanism = Route A (attention-bias mask), decided in the week-4 handoff.**
  A 2-D `{1=keep, 0=drop}` mask is passed as `encoder_attention_mask`;
  `Transformer1D.forward` already converts it to a `(1 - mask) * -10000` additive
  bias and threads it into all 16 layers. K/V are still projected for every
  token -> **VRAM-neutral** (measured: i23d stage unchanged at ~3.7GB system /
  3240MiB torch reserved, identical to baseline). Rejected alternatives:
  physical token deletion from the K/V sequence (Route B -- marginal VRAM win,
  batching complications, different semantics); zeroing K/V vectors (Route C --
  *incorrect*, a zero key still gets a 0 logit and non-trivial uniform softmax
  weight).
- **Vendored-source change:** `patches/triposr_sparse_cond.patch` (3 lines in
  `tsr/system.py`: `Optional` import + new `encoder_attention_mask` param +
  pass-through to `self.backbone`). Same re-apply pattern as
  `triposr_skimage_marching_cubes.patch`. **Not** a monkeypatch in pipeline
  code. The mask itself is built in `pipeline/i23d/generate.py`
  (`_build_sparse_cond_mask`, behind `--use-sparse-cond`).
- **Mask construction (fixed -- do not tune):** take the rembg alpha *after*
  `resize_foreground(0.85)` (same geometry the RGB sees), resize to 512 with
  `interpolate(bilinear, antialias)`, 16x16 block-mean -> 32x32 per-patch
  foreground fraction, **keep patch iff fraction > 0.1**; CLS always kept.
  For "a red ceramic vase" seed 42: 314/1025 tokens kept (CLS + 313 patches).
- **Why threshold 0.1 and not continuous / higher (week-4 litmus,
  `experiments/week4_sparse_cond_litmus*.py`, single image "a red ceramic
  vase"):** all masking variants are numerically stable (no NaN/Inf, fp32 *and*
  fp16, even a 5-token extreme mask; the `-10000` bias is fp16-safe -- unlike
  the week-1 SD-Turbo fp16 bug, this path is clean at the edges). The all-
  foreground no-op mask is **byte-identical** to baseline (SHA `27bced1d…`).
  But masking is a real intervention and **aggressive masking hurts structural
  health**: it breaks watertightness and inflates `mesh.volume` 1.6-2.5x
  (T=0.5: vol 2.2x, not watertight; T=0.9: vol 2.5x). The raw-continuous-
  fraction mask is worse still -- the `(1-mask)*-10000` scale makes any
  fraction below ~0.999 an effective hard drop *plus* partial suppression that
  **collapses** the mesh (vol 0.22x, not watertight). **T=0.1** is the only
  tested setting that stays watertight with the smallest deviation
  (vol 1.58x, chamfer 0.092 vs baseline). Chosen for structural health only.
- **Second-sample ablation ("a wooden chair with four curved legs", week-2
  masked input, final config T=0.1 via `--use-sparse-cond`):** same direction of
  effect as the vase, comparable magnitude. baseline v=26980 vol=0.01851
  watertight (euler 0, the pre-existing genus-1 handle); sparse v=45084
  (+67 %) vol=0.03317 (**1.79x**) watertight (euler -4 -- busier), chamfer
  0.0476, 231/1025 tokens kept. So within the two samples tested the effect is
  **not geometry-dependent**: masking background tokens consistently enlarges
  and adds topological noise to the mesh (vol 1.58-1.79x, verts +67-69 %) while
  T=0.1 keeps it watertight. Volume inflation was slightly larger on the chair.
- **Structural health is a necessary-not-sufficient gate.** Whether Sparse
  Conditioning actually *improves* output is deferred entirely to the week 6-7
  quantitative ablation (CLIP Score / ImageReward / Accept rate). The week-4
  litmus only confirmed the mechanism is stable and not structurally
  destructive at T=0.1 (on both test samples). Do not re-tune the threshold or
  mask formula before the week 6-7 numbers exist.
- **Flag contract (regression-verified 3x):** with `--use-sparse-cond` OFF,
  `image.png` / `image_masked.png` / `mesh.obj` SHA256 are byte-identical to the
  week-2 "a red ceramic vase" baseline (`e02c279b… / 9dfb2f62… / 27bced1d…`),
  `mesh.volume=+0.1445`, watertight. With the flag ON, stage (4) prints
  `[SPARSE-COND] on: ...`; no extra files, no extra subprocess. ON output is
  deterministic: full-orchestrator `mesh.obj` SHA `46127df9…` == the isolated
  litmus `sparse_mesh_T0.1.obj`.

## MLLM Verifier (Patch #9) -- added week 5

Pipeline stage (6) + the discrete reject/regenerate loop (contribution patch #3
in the priority list: "MLLM verify/regenerate loop -- discrete, reject-sampling
based, not gradient-based"). Opt-in: `scripts/run_baseline.py --use-verify-loop`
(default OFF; requires `--use-refiner`; triposr backbone only).

- **Model:** `llava-hf/llava-onevision-qwen2-0.5b-ov-hf`, fp16, loaded from the
  local path `third_party/llava-onevision-qwen2-0.5b-ov-hf/` (13 files, manual
  browser download -- see `MODELS.md`). Env `envs/mllm` (`transformers 5.15.1`).
  Isolated stage: owns the whole 6GB card while it runs.
- **Input = ONE 2x3 montage image, not 6 separate `<image>` tokens.** 6 AnyRes
  views = ~8.9k tokens -> ~12.8GB reserved on the 6GB card (WSL2 shared-memory
  fallback, ~240s per call -- unusable). Tiling the 6 renders into a single
  768x512 grid = ~1 image of AnyRes tokens. `build_montage()` keeps native
  256px cells.
- **Decomposed verifier -- the single-JSON call was tried first and FAILED.**
  Asking the 0.5B model for `{"accept": bool, "reason": str}` in one shot made it
  rubber-stamp `accept:true` for every plausible mismatch (e.g. "a red ceramic
  vase" vs a chair montage -> accept). A follow-up probe
  (`experiments/week5_verifier_discrimination_probe.py`) showed the model's
  perception and its **direct binary yes/no comparison** are both fine; only the
  structured-JSON instruction-following head collapses. So stage (6) instead
  asks the shapes that work and computes the verdict in Python:
    1. **Identity** -- week 5: CLOSED-FORM multiple choice
       (*"Which of these best matches...: [`<KNOWN_OBJECTS words>`, other]?"*),
       picked word vs the family from `parse_object()`. Open form
       (*"What object is shown?"*) too often returned `'Yes'`; closed form took
       the 8-prompt iter0 Accept rate 4/8 -> 7/8, regression 9/9.
       **REPLACED in week 6 (Task 6) with ONE binary yes/no** -- see
       "Identity question: N-way -> binary" below. The multiple-choice head
       collapses once `KNOWN_OBJECTS` grows past ~7.
    2. **Attributes** (one yes/no per colour / material / pattern word
       explicitly in **the RAW user prompt** -- week-6 fix, see below -- from
       fixed `COLORS` / `MATERIALS` / `PATTERNS` lists): *"Does the image show a
       `<attr>` `<object>`? Answer yes or no."* `<object>` is still the family
       noun from the refined prompt.
    3. `accept = (identity_status == "pass") AND all(attribute yes)`. The
       `reason` string is **built in `verify.py`**, never taken from the model's
       free text. Example: `identity: pass (picked 'chair' vs expected 'chair')
       | material: pass (asked 'wooden chair?' -> 'Yes')`.
- **`identity_status` is three-valued: `pass` / `fail` / `unknown`.**
  `unknown` = the refined prompt names no `KNOWN_OBJECTS` entry, OR the model
  picked `other` / off-list. **Conservative default: `unknown` -> reject, and
  the attribute questions are skipped** (identity already failed -- saves
  calls). This replaced a week-5 bug where `parse_object()` fell back to the
  last token of the refined sentence, which -- since every refiner sentence ends
  "...under soft even studio lighting." -- was always `lighting`, so any
  out-of-vocabulary object was rejected with the nonsense reason `expected
  'lighting'` and fed a garbage `plastic lighting?` question back to the
  refiner. `KNOWN_OBJECTS` is **the real week 6-7 evaluation object families
  only** (`wall clock, vase, chair, clock, mug, teapot, horse` -- extend it as
  new families enter the eval set, do NOT pad it with one-off / synthetic test
  objects); `IDENTITY_CHOICES` (the words shown to the model) is auto-derived as
  the set of last words. An object outside the families legitimately returns
  `unknown`.
- **Attribute scope = the RAW user prompt (week-6 architectural fix, done).**
  Attribute words are parsed from `--raw-prompt` (the user's original
  sentence), **never** from stage (1)'s enriched output. This matches the
  "Proposed Method" chapter (the MLLM compares the render against *the user's
  original sentence*) and removes the week-5 failure mode where the refiner
  *added* an attribute the user never stated and the verifier then rejected the
  render for it (`metal wall clock` -> refiner adds "convex glass face" ->
  verifier asks `glass wall clock?` -> "No" -> false reject). Only the identity
  anchor (`parse_object`) and the `<object>` noun in the attribute question
  still come from `--prompt` (the refined sentence) -- that is where the
  reliable `KNOWN_OBJECTS` match lives, and it may be the only English text when
  the user typed Persian. **Consequence:** a Persian raw prompt yields no
  colour/material/pattern questions (identity-only) until Patch #11 adds a
  Persian attribute lexicon -- an accepted, documented limit, consistent with
  deferring Persian fine-attribute evaluation to week 6 / Patch #11.
- **`PATTERNS` attribute category (week-6).** `PATTERNS = {floral, geometric,
  striped, plain}`, a third fixed list parallel to `COLORS` / `MATERIALS`. Same
  trigger + question shape: only asked when the raw prompt explicitly contains
  one of those words, as a yes/no *"Does the image show a `<pattern>`
  `<object>`?"*. A pattern the user names that is not in the list is simply not
  verified ("other" = out of scope), exactly like an unlisted colour/material.
  This is a real closure of the week-5 "طرح گل / floral pattern not verified"
  gap for the vase family, not just a deferral.
- **Observation (report, do not "fix" by prompt engineering -- stop rule).** The
  attribute yes/no answer correlates with object identity: on the correct object
  the model tends to answer "Yes" to any stated colour/material; on the wrong
  object it answers "No, the image does not show a...". On every scenario tested
  so far the resulting verdict is still correct, but a "right object / wrong
  colour" case is not yet exercised. Flagged for a targeted probe, not a tweak.
- **The loop (`run_verify_loop()` in `run_baseline.py`):** `MAX_VERIFY_ITERS = 2`,
  **hard-coded** (Chapter "Proposed Method" allows 2-3; started conservative at
  2, may rise in week 6-7 with quantitative evidence -- not an exposed
  hyperparameter). iter0 = normal refine -> stages (2)->(6). On Reject the
  verifier's `reason` is fed back to stage (1) as `refine.py --feedback
  "<reason>" --prev-prompt "<rejected sentence>"` (a REVISE pass, see the
  Prompt Refiner section), then (2)->(6) rerun. First Accept -> stop. All iters
  Reject -> the **last** iteration's output is used (not a rollback to iter0),
  logged as `FINAL: max iters (2) reached -- REJECTED -- using iter1 output`,
  and **the orchestrator still exits 0** (a data state, not a run error -- same
  convention as `refine.py`'s defensive fallback).
- **Per-iteration artefacts:** `results/baseline/<run_id>/iter{k}/` each holds
  the canonical-named files (`prompt_refined.txt`, `image.png`,
  `image_masked.png`, `i23d_input.png`, `scene_codes.pt`, `mesh.obj`,
  `renders/`, `verify.json`, `verify_montage.png`) -- stage scripts know nothing
  about iterations, only the `--output-dir` the orchestrator passes changes.
  After the final iteration is chosen its files are **copied** (not symlinked --
  WSL2/Windows interop) to the run-dir root with canonical names, so every
  current/future evaluation tool that expects
  `results/baseline/<run_id>/{mesh.obj,renders/,...}` keeps working. `log.txt`
  stays at the root with a per-iteration summary and the final decision.
- **Measured VRAM / time (GTX 1660Ti):** model load ~1.8GB reserved; whole-stage
  peak **~3.1-3.9GB reserved / ~3.7GB nvidia-smi** (well inside 6144; the
  pipeline peak is still stage (2) SD-Turbo at ~5.8GB). Per verify call
  ~12s identity-only, +~11s per attribute question (worst case seen ~35s for
  identity + 2 attributes). Full `--use-verify-loop` run: ~200s when iter0
  accepts, ~375s when it runs both iterations.
- **`verify.py` CLI (week-6):** now takes **both** `--prompt` (refined sentence,
  required -- identity anchor + `<object>` noun) **and** `--raw-prompt` (required
  -- the only source of verified attribute words). `verify()`'s Python signature
  gained the same second arg
  (`verify(model, processor, montage, ref_prompt, raw_prompt)`).
  **What `run_verify_loop()` passes as `--raw-prompt` (Task-3 language bridge):**
  for an **English** input, the original raw prompt (unchanged); for a
  **non-English** input, the stage-(1a) **literal fa->en translation**
  (`iter{k}/prompt_translation.txt`, from `refine.py --translation-output`) --
  NOT the original non-English text, NOT the (1b) enriched sentence. Decided at
  the same `needs_translation()` point stage (1) already uses. Keeps
  `COLORS`/`MATERIALS`/`PATTERNS` English-only. The loop logs which proxy it
  used (`[loop] iterK attr-match proxy = ...`).
- **Flag contract (regression-verified):** with `--use-verify-loop` OFF,
  `image.png` / `image_masked.png` / `mesh.obj` SHA256 are byte-identical to the
  week-2 "a red ceramic vase" baseline (`e02c279b… / 9dfb2f62… / 27bced1d…`) --
  the loop lives in a separate `run_verify_loop()` branch that the default path
  never enters. The week-6/Task-3 changes touch **only** `verify.py` and
  `refine.py`'s new optional `--translation-output` (both invoked solely inside
  that branch, or -- for `refine.py` -- also by `--use-refiner`, where the new
  arg is simply not passed), plus the `--raw-prompt` / `--translation-output`
  args added to the branch's stage calls. `refine.py` with `--use-refiner` but
  no `--translation-output` behaves exactly as before. Guards: `--use-verify-loop` without `--use-refiner`
  -> explicit `SystemExit`; `--use-verify-loop` with `--backbone hunyuan3d` ->
  explicit `SystemExit` (the verifier needs the stage (5) renders hunyuan3d
  does not produce).
- **Litmus / regression scripts** (`experiments/`): `week5_mllm_verifier_litmus.py`
  (v1 single-JSON fail -> v2 montage fixes VRAM but rubber-stamps -> v3
  decomposed, 7/7 scenarios correct, greedy byte-identical x3; **standalone --
  defines its own `verify()`, NOT updated for the week-6 signature, kept as the
  frozen v1->v3 record**); `week5_verifier_discrimination_probe.py` (why the
  JSON call fails); `week5_verify_regression.py` (imports the real `verify.py`,
  updated to the `raw_prompt` signature with identity-focused raw prompts, still
  9/9: the 7 v3 scenarios + the e2e horse unchanged, gnome `unknown`);
  `week6_verifier_scope_litmus.py` (the week-6 attribute-scope check -- see
  below).

### Prompt Refiner -- REVISE pass added week 5

Stage (1) gained a third mode for the verify loop, on top of (1a) translate and
(1b) enrich:

- **`refine.py --feedback "<verifier reason>" --prev-prompt "<rejected
  sentence>"`** (both or neither; single mode only; guarded). Present => the
  enrichment pass is replaced by ONE **REVISE** pass using
  `pipeline/prompt_refiner/system_prompt_revise.txt` (version-controlled,
  citable, same style as the other two system prompts). It rewrites
  `--prev-prompt` to address the inspector's problem **without changing the
  object identity**, keeping every user-stated attribute.
- Translation pass (1a), decoding (greedy + `repetition_penalty=1.2`), and the
  defensive fallback checks are **unchanged**. The one difference: on a junk
  revision the fallback writes **`--prev-prompt` verbatim** (the last usable
  refined sentence), not the raw prompt, so a bad revision can never drop the
  loop below iteration 0. Still prints `[REFINER] WARN fallback ...` and
  **exits 0**.
- **English only for now.** The verify loop is tested on English prompts;
  Persian-input loop behaviour is deferred to week 6 alongside Patch #11 so it
  does not get entangled with the known Qwen3-1.7B Persian object-vocabulary
  gap.

### First-attempt Accept rate (week 5, sample -- not the week 6-7 statistic)

Tool: `scripts/eval/verify_accept_rate.sh` -- runs the full
`--use-refiner --use-verify-loop` pipeline on 8 natural English prompts from
known families; outputs under `results/eval/verify_week5/<ts>/`. This is a
sanity sample so the reject/regenerate path has a denominator, NOT the
quantitative Accept-rate figure (that is week 6-7 with CLIP Score /
ImageReward on the full prompt set).

Run `20260829-130718`, seed 42, TripoSR, **closed-form identity question**
(the run `20260829-115225` with the earlier open question scored only 4/8 --
see the history note below):

| prompt | iter0 | after loop | note |
|---|---|---|---|
| a red ceramic vase | **accept** | accept (1 iter) | identity+colour+material all pass |
| a wooden chair | **accept** | accept (1 iter) | |
| a decorative wall clock | **accept** | accept (1 iter) | |
| a mug | **accept** | accept (1 iter) | (open form: iter0 reject `'Yes'` -> needed iter1) |
| a teapot | **accept** | accept (1 iter) | (open form: iter0 reject `'Yes'` -> needed iter1) |
| a blue ceramic teapot | **accept** | accept (1 iter) | (open form: rejected at max iters -- `'Yes'` both times) |
| a leather chair | **accept** | accept (1 iter) | refiner added "dark brown"; brown+leather both pass |
| a metal wall clock | reject | **reject (max iters)** | identity passes; refiner-added "glass face" -> verifier asks `glass wall clock?` -> "No" -> attribute fail both iters |

**First-attempt (iter0) Accept rate: 7/8.** After the loop: 7/8 (the loop cannot
fix `metal wall clock` -- the reject is a real attribute mismatch, not
flakiness). Small hand-picked sample, not the week 6-7 statistic.

**History -- why the identity question is closed-form.** The first version asked
the OPEN question *"What single object is shown in this image? Answer with one
or two words."* On the `20260829-115225` run the 0.5B model answered `'Yes'` on
the mug, teapot and blue-ceramic-teapot montages -- a non-answer that the
`unknown -> reject` guard correctly caught but which dragged the iter0 Accept
rate down to 4/8 for no real pipeline reason (mug/teapot recovered on the iter1
re-render; blue-ceramic-teapot stayed stuck and was rejected at max iters).
Replacing it with the closed-form multiple choice (`20260829-130718`) fixed all
three (7/8, regression still 9/9). The one remaining reject (`metal wall clock`)
is genuine *for that week-5 code*: the refiner enriches "a metal wall clock"
with "convex glass face", then the verifier's own `glass wall clock?` question
fails on the TripoSR render -- an attribute the *refiner* introduced, not the
user. **Resolved in week 6** by the attribute-scope fix below (verifier checks
only **raw-prompt** attributes) -- `metal wall clock` now accepts.

### Verifier attribute-scope fix -- week 6 (done)

The week-5 note above asked "should the verifier only check user-stated
attributes?". Decision: **yes** (matches the "Proposed Method" chapter -- the
MLLM compares the render against *the user's original sentence*). Implemented in
`pipeline/verifier/verify.py`:

- Attribute words (`COLORS` / `MATERIALS` / new `PATTERNS`) are parsed from the
  **raw user prompt** (`--raw-prompt`), never from the refiner's enriched
  sentence. Identity check + the `<object>` noun still come from `--prompt`
  (the refined sentence). `verify()` gained a matching second positional arg.
- New `PATTERNS = {floral, geometric, striped, plain}` list, same trigger /
  yes-no-question shape as colour/material -- closes the week-5 "floral pattern
  not verified" gap for the vase family.
- **No default-path change:** `verify.py` is only invoked inside
  `run_verify_loop()`; `--use-verify-loop` OFF is still byte-identical to the
  week-2 baseline. The only orchestrator edits are the `--raw-prompt` /
  `--translation-output` args added to the loop's stage calls.
- **Language bridge (Task 3, week-6).** For non-English input the string
  `verify.py` keyword-matches `COLORS`/`MATERIALS`/`PATTERNS` against is the
  **stage-(1a) literal fa->en translation** (`prompt_translation.txt`), not the
  Persian raw text and not the (1b) enriched sentence. English input is
  unchanged (matches on the raw prompt). See the "`verify.py` CLI (week-6)"
  bullet above; `refine.py --translation-output` in the Prompt Refiner section.
  This replaces the earlier "Persian raw prompt -> identity-only" limitation:
  a translated Persian prompt now gets its colour/material/pattern words
  checked, in English.

**Fast regression (`experiments/week6_verifier_scope_litmus.py` -- replays the
real `verify()` over the week-5 sweep `20260829-130718`'s on-disk renders, so
stages (1)-(5) inputs are byte-identical to week 5 and any verdict change is
purely the scope fix; output under
`results/experiments/week6_verifier_scope/`):**

| check | result |
|---|---|
| week-5 accepts that still accept | **7/7** (no regression) |
| `a metal wall clock` (week-5: reject at max iters) | **flips to accept** -- raw prompt has only "metal"; `metal wall clock?` -> "Yes"; the refiner-added `glass` question is no longer asked |
| new accept rate on the 8-sample set | **8/8** |
| `PATTERNS` question fires (extra case, raw = "...floral pattern") | **yes** -- `floral vase?` -> "Yes" -> pass |
| identity regression `week5_verify_regression.py` (updated to the new signature) | **9/9**, unchanged |

VRAM peak 3128 MiB reserved -- unchanged. Note the 8/8 is on the same small
hand-picked week-5 sample; it is **not** the week 6-7 quantitative Accept-rate
figure (that is still CLIP Score / ImageReward on the full prompt set). What
this litmus establishes is narrower: the scope fix removes one class of false
reject (refiner-introduced attributes) without regressing any week-5 accept.

### First full Persian verify-loop run (week 6) -- run `20260830-084752`

`run_baseline.py --prompt "یک گلدان تزئینی با طرح گل" --use-refiner
--use-sparse-cond --use-verify-loop --backbone triposr --seed 42` -- the first
end-to-end test of the reject/regenerate loop on **Persian** input. Completed
cleanly (exit 0); **FINAL: REJECTED at max iters (2)** -- a valid data state,
not an error.

**The language bridge and PATTERNS worked exactly as designed:**
- (1a) translation: `"a decorative vase with floral design"` -- byte-matches
  the documented Qwen3 output (NLLB-litmus table item #12).
- (1b) enrich iter0: `"A ornate porcelain vase with intricate floral patterns,
  featuring a glossy surface and a slender stem, ..."`;
  (1b) REVISE iter1: `"A detailed floral porcelain vase with a glossy surface
  and a slender stem, ..."`.
- attr-match proxy = the (1a) translation (logged), NOT the Persian text, NOT
  the enriched sentence. **PATTERN trigger fired**: `"floral"` detected ->
  `floral vase?` -> "Yes" -> **pass** (both iters). `vase` **is** in
  `KNOWN_OBJECTS` (`wall clock, vase, chair, clock, mug, teapot, horse`) -- no
  scope-creep decision needed.
- Sparse Conditioning engaged both iters (T=0.1): iter0 kept 323/1025 tokens,
  mesh v=107993 f=216010 **volume +0.2364 watertight**; iter1 kept 305/1025,
  mesh v=86809 f=173586 **volume +0.2010 watertight**. Geometry-health gate
  passes; no SHA regression check applies (new prompt; SHA regression is only
  defined for the flag-OFF path).

**Why it was rejected -- verifier IDENTITY, not attributes.** On both iters the
0.5B verifier, shown the 2x3 montage of the TripoSR mesh renders, answered the
closed-form identity question with **`teapot`** (expected `vase`) -> `identity:
fail` -> reject; the REVISE pass could not move it. This is a
verifier-perception / geometry-quality outcome (a narrow-necked slender-stem
vase render reads as a teapot to the small model), **not** a wiring, language-
bridge, or PATTERNS problem -- those all behaved correctly. Logged as a
finding; not to be "fixed" by padding `KNOWN_OBJECTS` or prompt-engineering the
identity question (week-5 stop-rule). Timings: total 351s (2 full iters); VRAM
peak across stages 5844 MiB reserved / 5937 MiB nvidia-smi (stage (2) SD-Turbo,
as always).

  *Update (Task 6): this run is Group A #12 of the Patch #11 sweep. Re-verified
  against its cached renders with the binary-identity verifier, iter0 now
  ACCEPTS (`vase?` -> Yes, `floral vase?` -> Yes) -- the old `teapot`
  mis-identification was the N-way head, not perception. See
  `verify_corrected.json` in the run dir.*

### Identity question: N-way multiple choice -> per-prompt binary (week 6, Task 6)

**Why the redesign.** The Patch #11 sweep (below) needs the verifier to cover
16 object families, not the week-5 7. 9 of the 12 test families (table, sofa,
bed, plate, bowl, wrench, screwdriver, tape measure, candle holder) were not in
`KNOWN_OBJECTS`, so their correct answer was not even an option -> auto-reject
on `identity: unknown` regardless of mesh quality. The 12-prompt set was fixed
**before** the sweep, so growing the object set is legitimate (unlike the
post-hoc "gnome" rejection).

**A straight expansion of the multiple-choice list fails -- measured.** With
`KNOWN_OBJECTS` = 16 shown as `[...16 words..., other]`, the 0.5B model's N-way
decision head **collapses: it answers "chair" for almost every render**. On the
SAME cached renders (no regen): `week5_verify_regression` **9/9 -> 5/9**
(vase/mug/horse all -> "chair"); `week6_verifier_scope_litmus` **7/7 -> 4/7**
week-5 accepts, sample rate **8/8 -> 5/8**. The week-5 discrimination probe had
already shown the model's *perception* and its *direct binary* comparison are
fine at this scale -- only the structured N-way head breaks (same failure class
as the original single-JSON call).

**The fix (implemented): identity is now ONE binary yes/no, like every
attribute question.**
- `KNOWN_OBJECTS` kept at the 16-family list, but used **only** for Python-side
  whole-word (`\b...\b`) keyword matching against the **proxy string**
  (`raw_prompt` -- the English prompt, or stage (1a)'s fa->en translation).
  Never shown to the model. (The `\b` match also fixes "table" matching
  "adjus*table*" -> "an adjustable wrench" no longer resolves to `table`.)
- If a keyword matches -> ask *"Does the image show a `<keyword>`? Answer yes
  or no."*, parse with the same `yn()` as colour/material/pattern. yes ->
  `identity_status="pass"`, no/unparseable -> `"fail"`.
- No keyword -> `identity_status="unknown"` -> conservative reject, attribute
  questions skipped (unchanged week-5 default).
- `IDENTITY_CHOICES` / `_pick_choice()` deleted. `ref_prompt` (the refined
  sentence) is now **output metadata only** -- identity AND attributes both key
  off the proxy string.
- `accept` / `reason` still assembled in Python.

**Regression (cached renders, no regen) -- CLEAN, matches the Task-2 baseline:**

| check | N-way (16-opt) | **binary (this fix)** |
|---|---|---|
| `week5_verify_regression` (9 cases) | 5/9 | **9/9** |
| `week6_verifier_scope_litmus` week-5 accepts | 4/7 | **7/7** |
| `week6` -- `metal wall clock` flip reject->accept | (lost in noise) | **preserved** |
| `week6` -- 8-sample accept rate | 5/8 | **8/8** |
| `week6` -- PATTERNS question fires | yes | **yes** |

The 0.5B model answers the binary identity question cleanly ("Yes" /
"No, the image does not show a ...") -- exactly as the week-5 probe predicted.

### Patch #11 fa/en sweep

`scripts/eval/patch11_fa_en_sweep.py` (new; resumable; no pipeline change --
spawns `run_baseline.py` per prompt, parses its outputs) runs the 12 Patch #11
Persian prompts (Group A) paired with correct-English equivalents (Group B)
through the full `--use-refiner --use-sparse-cond --use-verify-loop` path,
seed 42. Output: `results/eval/patch11_fa_en_sweep/<ts>/summary.{csv,json}`.

Sweep dir `20260830-091132` -- **complete, 24/24**. Provenance per item is in
`summary.{csv,json}` (`reverified` / `rerun` columns):
- **11 items `replay`** (A02 A03 A07 A11 A12, B02-B07): ran first under the
  broken 16-option verifier, then re-verified in place against their cached
  renders with the binary verifier
  (`experiments/task6_reverify_completed_sweep.py`; writes
  `<run_dir>/verify_corrected.json`, `runs.tsv` `*-reverified`; `parse_run`
  prefers the sidecar). Their FINAL verdict came from **iter0**, so the stale
  REVISE feedback never touched them.
- **8 items `rerun`** (A01 A04 A05 A06 A08 A09 A10, B01): their Task-6 replay
  verdict came from **iter1**, whose mesh was built from a REVISE fed a
  broken-verifier reason (noise). Re-run FULL from scratch under the binary
  verifier (`experiments/task7_rerun_iter1_contaminated.py`, `runs.tsv`
  `done-rerun`) so any 2nd iteration gets a real REVISE reason.
- **5 items `fresh`** (B08-B12): ran directly under the binary verifier.

**Result -- Group A "6/12 accept" resolved into 3 numbers (Task 8, classified
against `experiments/nllb_litmus.py`'s expected-object rubric;
`identity_classification` per row in `summary.{csv,json}`):**

| Group A class | n | items |
|---|---|---|
| **genuine_accept** (accept, matched keyword == rubric's expected object) | **5** | A01 A03 A07 A11 A12 |
| **spurious_accept** (accept, but matched a DIFFERENT in-vocab object) | **1** | A02 |
| **correctly_rejected** (reject, `identity_status=unknown`) | **6** | A04 A05 A06 A08 A09 A10 |

Group B: **12 / 12, all genuine_accept**.

The Task-7 re-run moved **A01** and **B01** ("a wooden table" / میز چوبی ->
"a wooden table") from reject to accept: iter0 still fails identity ("tabletop"
render reads as not-a-table), but with a *real* reject reason the REVISE pass
rewrites to "...dining table with a clear visible leg design", whose render
passes `table?` -> Yes. Under the stale-noise REVISE in Task 6 that recovery
did not happen.

The 6 `correctly_rejected` are all **`identity: unknown`** -- the Qwen3-1.7B
fa->en translation produced a word not in `KNOWN_OBJECTS`, so the object was
lost at the **translation stage**, not the verifier (بشقاب -> "a flashlight",
کاسه سفالی -> "A sandal case", قوری -> "a blue tea bag", پیچ‌گوشتی -> "a
two-pronged pliers", متر نواری -> "a metal wire strip", شمعدان -> "a red
candle").

**Structural finding (discussion-chapter limitation): translation-induced
object substitution is INVISIBLE to the verifier when the mistranslation lands
on another in-vocabulary term.** Concrete case A02: "مبل تک‌نفره" (a one-seat
sofa) -> stage (1a) mistranslates to **"a single bed"** -> stage (1b) enriches a
bed -> t2i renders a bed -> the verifier's identity ground truth is
`parse_object("a single bed")` = `"bed"` -> it asks *"Does the image show a
bed?"* -> "Yes" -> **the whole pipeline self-consistently and confidently
accepts a bed for a sofa prompt.** This is *worse* than an out-of-vocabulary
`identity: unknown` reject: that is a caught failure, this is a **false
positive** the pipeline cannot see, because identity ground truth is derived
from the same Stage-1 translation that is already wrong. On this held-out-style
set it is 1/12, but it is a real class, not noise. It is the motivating case
for the (separately tracked) **Task 9 translation-fidelity self-check** -- an
independent check that the Stage-1 translation actually denotes the source
object, since nothing downstream can. Interpretation / adopt-reject stays the
architecture chat's call against `summary.csv` -- not decided here.

Anomaly to ignore: `wall_s` for B03 (~26000s) / B07 (~780s) is inflated -- those
runs straddled an idle gap / session boundary; artifacts and verdicts are
unaffected.

### Held-out final-ablation sweep (Task 10)

`scripts/eval/final_ablation_sweep.py` (new; resumable via `runs.tsv` like the
Patch #11 sweep; no pipeline change). A **held-out** 20-prompt set (20 English +
20 Persian equivalents, `EN_PROMPTS` / `FA_PROMPTS` in the script) with **zero
overlap** with the Week 3-6 dev set of 12 Persian prompts -- every object one of
the 16 `KNOWN_OBJECTS` families, balanced coverage (each family >=1; wall clock
/ candle holder / vase / chair x2), and COLORS/MATERIALS/PATTERNS each exercised
with >=2 values >=2x. This is the set for the final CLIP Score / ImageReward
table, so the dev 12 stay uncontaminated.

Conditions (cumulative): 1 baseline (no flags), 2 `--use-refiner`, 3
`+--use-sparse-cond`, 4 `+--use-verify-loop`; all `--backbone triposr --seed
42`. **20 English x 4 conditions + 20 Persian x cond 4 only = 100 runs.** The
Persian cond-4 runs are a held-out re-confirmation of the Patch #11
Persian-vs-English accept-rate gap without a separate sweep. Output:
`results/eval/final_ablation_sweep/<ts>/summary.{csv,json}`. CLIP Score /
ImageReward are a **separate follow-up** -- this task only produces the
render/mesh artifacts + the accept/iters/identity/attr/translation/wall table
(cond 1-3 have no verify verdict; those columns read `n/a`).

**(a) `parse_object` precedence hardening (Task 10 pre-check).** Overlapping
`KNOWN_OBJECTS` entries ("wall clock" vs "clock", "tape measure" vs a bare word)
were resolved correctly only because the multi-word entries happened to be
written first in the list. Hardened: `parse_object` now iterates
`_KNOWN_BY_SPECIFICITY = sorted(KNOWN_OBJECTS, key=(word-count, char-len),
reverse=True)` -- most-specific-first, **independent of list order**, so a
reorder / new entry can't silently break it. Behaviour on the current 16-list
is unchanged. Verified: `experiments/task10_precheck_parse_object.py` 11/11
("a round black metal wall clock" -> `wall clock`, "a square wooden wall clock
..." -> `wall clock`, "a plain green alarm clock" -> `clock`), and
`week5_verify_regression` 9/9 + `week6_verifier_scope_litmus` 7/7 + flip + 8/8
still clean.

**(b) Held-out items #11 and #16 trigger 3 attribute categories at once by
design** -- #11 "a white porcelain teapot with a floral pattern" (colour
`white` + material `porcelain` + pattern `floral`), #16 "a blue ceramic plate
with a geometric pattern" (`blue` + `ceramic` + `geometric`). This is a
deliberate verifier-scope stress test (all three of COLORS/MATERIALS/PATTERNS
firing in one verify call), **not** a flaw in the prompt set.

**(c) Persian held-out items #14 and #19 are expected to reproduce known
mistranslations.** #14 "یک مبل سه‌نفره پارچه‌ای سبز" may translate with "bed" /
without "sofa" (the Week-3/Patch-11 "مبل -> bed" pattern -- "sofa" is not a
robust Qwen3-1.7B output for مبل), and #19 "یک پیچ‌گوشتی چهارسو با دسته‌ی آبی"
may translate to "pliers" / another tool (the "پیچ‌گوشتی -> pliers" pattern). If
they occur, that is **confirmation of an already-documented structural
limitation of the Qwen3-1.7B fa->en stage** (see the Patch #11 sweep result
above), NOT a new bug to investigate.

#### Held-out sweep -- result + fidelity classification (Task 11)

Sweep dir `20260831-095548`. **99/100 runs complete** (en14c2 failed -- see the
side note below). Cond-1/2/3 produce artifacts only (no verify verdict); cond-4
is the full pipeline. Raw cond-4 accept: **EN 16/20, FA 10/20**. Task 11
classified all 40 cond-4 runs against the approved Task-10 ground-truth table
(object + colour/material/pattern), EN proxy = the prompt, FA proxy = the
stage-1 translation -- same method as the Task-8 dev-set pass, now with
per-attribute fidelity, not just object identity. Outputs:
`results/eval/final_ablation_sweep/20260831-095548/cond4_classification.csv` +
a `cond4_classification` block in `summary.json`.

| category | EN | FA |
|---|---|---|
| **genuine_accept** (accept; object correct; every GT attribute matched_correct) | **16** | **6** |
| **coverage_gap_accept** (accept; object correct; no drift; but a GT attribute was silently dropped from the proxy and never checked) | 0 | 1 |
| **spurious_accept** (accept; object mismatches GT, OR a triggered attribute's value contradicts GT) | 0 | **3** |
| **correctly_rejected** (reject; `identity_status=unknown` -- proxy drifted out of vocabulary) | 0 | 7 |
| **rejected_on_real_signal** (reject on identity/attribute fail with an accurate proxy -- a generation/geometry failure, not a translation artifact) | 4 | 3 |
| total | 20 | 20 |

**(a) The held-out EN accept rate is 16/20 (80%). This is the headline
accept-rate number and it SUPERSEDES the earlier dev-set 12/12.** The 12/12
came from prompts that are close paraphrases of the Week-3 dev set the verifier
vocabulary and prompt style were tuned on; it reflects dev-set proximity, not
generalisation. Running a genuinely held-out set *before* finalising any
accept-rate claim is exactly the methodological check that surfaced this -- so
16/20 (with the breakdown above), not 12/12, is the number that goes in the
evaluation chapter.

**(b) SECONDARY validation only -- not a criterion change.** The FA
spurious/coverage-gap cases are further evidence for the translation-fidelity
finding (Task 8): fa#4 "شمعدان آهنی مشکی" -> "a brass candle holder" (material
**iron -> brass** drift, plus "black" dropped) -> accepted; fa#11 "قوری چینی
سفید با طرح گل" -> "...porcelain **bowl**" (object **teapot -> bowl** drift) ->
accepted; fa#15 "تخت‌خواب دونفره ... فلزی مشکی" -> "a two-seater **chair** with
a **red** metal frame" (object **bed -> chair** + colour **black -> red** drift)
-> accepted; fa#1 "ساعت دیواری گرد فلزی مشکی" -> "a round metal wall clock"
("black" dropped -> never verified) -> accepted. In every case the pipeline
is self-consistent with a translation that is already wrong, so nothing
downstream can catch it. **This data is logged as secondary/confirmatory
evidence and is explicitly NOT used to move Task 9's pre-committed adoption
criterion, which stays locked to the original 12-item dev set.**

**(c) Generation/geometry weakness, independent of the language pipeline.**
Items **#2** ("square wooden wall clock with a geometric pattern") and **#13**
("round marble table") are `rejected_on_real_signal` in **both** EN and FA, on
**accurate** proxies (the FA translations for both were correct). Both fail the
identity yes/no on the render. So for these object/attribute combinations the
weak link is SD-Turbo -> TripoSR generation quality, not translation -- the
verify loop is correctly rejecting a bad render.

**(d) Side note -- en14c2 N/A + sparse-cond fixes marching cubes.** en14
condition 2 (`a green three-seat fabric sofa`, `--use-refiner` only) fails
deterministically in stage (4): TripoSR's skimage marching cubes raises
`ValueError: Surface level must be within volume data range` on that generated
image (degenerate/uniform density field). It is **excluded from condition-2's
denominator** (cond-2 EN = 19/19 usable), not counted as a failure. en14
conditions 1, 3, 4 all succeed -- notably 3 and 4 differ from 2 only by
`--use-sparse-cond`, so **enabling Sparse Conditioning happens to avoid this
marching-cubes edge case** for this input. Minor observation, not investigated
further here.

### CLIP Score / ImageReward -- computed + aggregated (Tasks 12-14)

`scripts/eval/compute_metrics.py` (env `envs/eval_metrics`, read-only, NOT
pipeline) scored all **99** completed held-out runs (en14c2 = N/A, no renders):
CLIP Score = `2.5*max(0, cos)` with `openai/clip-vit-base-patch32` (ViT-B/32);
ImageReward v1.0 (`THUDM/ImageReward`). Both are the **mean over the 6 TripoSR
render views** the verify loop saw (not the SD-Turbo image). Two reference
texts per run: `*_intent` (vs the approved short English prompt) and
`*_selfconsistency`. Per-item file: `results/eval/metrics/20260901-105021/
scores.csv`; aggregates by `scripts/eval/aggregate_metrics.py`.

**Task-14 methodological fix -- EN self-consistency reference.** Task 12 set EN
`*_selfconsistency = *_intent` for ALL conditions, but conditions 2-4 feed
SD-Turbo the refiner's **enriched Stage-2 prompt** (`<run_dir>/prompt_refined.txt`),
not the short intent text -- so the cond-1-vs-2-4 comparison was
apples-to-oranges (phrasing distance confounded with pipeline quality). Fixed
(`scripts/eval/rescore_en_selfconsistency.py`): EN cond 2/3/4
`*_selfconsistency` recomputed against `prompt_refined.txt`; EN cond 1 (no
refiner) and all FA rows unchanged; `*_intent` never touched. Corrected files
alongside the originals: `scores_corrected.csv`, `aggregates_corrected.{csv,json}`,
`rescore_log.json`. (ImageReward truncates text to 35 tokens -- applies to every
enriched ref equally.)

**EN group -- per-condition means (held-out 20-item set), both reference
trends** (n: cond1/3/4 = 20, cond2 = 19):

| cond | clip_intent | clip_self (corrected) | imagereward_intent | imagereward_self (corrected) |
|---|---|---|---|---|
| 1 baseline            | 0.7364 ± 0.073 | 0.7364 (= intent) | -0.631 ± 1.043 | -0.631 (= intent) |
| 2 +refiner            | 0.7176 ± 0.087 | 0.7454 ± 0.092 | -0.9201 ± 0.960 | -0.9703 ± 0.883 |
| 3 +refiner+sparse     | 0.6758 ± 0.102 | 0.6972 ± 0.112 | -1.4776 ± 0.885 | -1.4568 ± 0.814 |
| 4 +refiner+sparse+vfy | 0.6971 ± 0.084 | 0.7139 ± 0.097 | -1.4039 ± 0.863 | -1.3903 ± 0.777 |

`clip_intent` measures match to the user's original short request;
`clip_self` (corrected) measures match to the text actually given to the
generator at each stage. Trends:
- `clip_intent` 1->4: 0.7364, 0.7176, 0.6758, 0.6971 -- cond4 < cond1, trough at cond3.
- `clip_self`   1->4: 0.7364, 0.7454, 0.6972, 0.7139 -- cond4 < cond1, trough at cond3.
- `imagereward_intent` 1->4: -0.631, -0.9201, -1.4776, -1.4039 -- cond4 < cond1.
- `imagereward_self`   1->4: -0.631, -0.9703, -1.4568, -1.3903 -- cond4 < cond1.

**The self-consistency trend is NOT flat or increasing** -- under the
like-for-like reference the decline from cond 1 to cond 4 persists, with the
same shape (trough at cond 3, partial recovery at cond 4). Correcting the
reference raises the enriched-condition levels only slightly (`clip` +0.017 to
+0.028; `imagereward` mixed, within ~0.05). So the Item-1 decline is **not
primarily a prompt-phrasing artifact** -- it holds when the image is scored
against exactly what was asked of the generator.

**Items 2 and 3 (cond-4 breakdown by identity_classification; FA
selfconsistency-minus-intent gap) are unchanged by this fix** -- they are
within-cond-4 per-item comparisons and FA rows were never re-scored. Carried
forward from Task 13 verbatim (`aggregates.json` / `aggregates_corrected.json`
`part2_*` / `part3_*` are identical). Key figures retained: cond-4
`spurious_accept` mean `clip_intent` 0.580 vs `genuine_accept` 0.726 (EN+FA);
FA `clip` self-minus-intent gap largest for `spurious_accept` (+0.120) vs
near-zero for `genuine_accept` (+0.012).

### Condition-3 CLIP dip -- investigated and closed (Task 15/16)

The cond-1 -> cond-3 decline in `clip_intent` / `imagereward_intent` (trough at
cond 3, partial recovery at cond 4), which holds under both the intent and the
corrected self-consistency reference (Task 14), was checked against the
already-logged per-run geometry-health stats (`scripts/eval/geom_corr_task15.py`;
outputs in `results/eval/metrics/20260901-105021/geom_corr_task15.{csv,json}`).
Read-only, no pipeline change, threshold=0.1 and the Week-4 continuous
frac-mask design stay frozen.

1. **Mesh-size hypothesis (volume / vertex / face count) -- RULED OUT.**
   Within-cond-3 Pearson r of `clip_intent` with volume / vertices / faces is
   ~-0.10 to -0.13 (ImageReward ~-0.22 to -0.24) -- near zero. The single
   largest geometry change (#13 "round marble table", volume x24.4, +104k
   vertices) shows **~zero** CLIP change cond2->cond3 (+0.004); the largest CLIP
   drop (#2 "square wooden wall clock ...", d=-0.144) has a negligible
   *absolute* geometry change (volume 0.002 -> 0.042). Paired d_clip vs
   magnitude-of-geometry-change: all |r| <= 0.26.

2. **Foreground-signal hypothesis -- SUPPORTED.** Within cond 3,
   `kept_token_fraction` (the sparse-cond mask's literal conditioning quantity
   -- fraction of the 1025 DINO tokens the alpha>threshold rule keeps)
   correlates **moderately-to-strongly** with `clip_intent` (r ~= +0.673) and
   `imagereward_intent` (r ~= +0.545). Interpretation: sparse conditioning's
   benefit degrades for generations where the object occupies a small fraction
   of the frame -- the mask discards most tokens as "background" regardless of
   whether discarding them harms reconstruction. This is a **genuine,
   documented boundary condition of Patch #2**, not a general regression.

3. **Overlap with cond-4 `rejected_on_real_signal` {2,10,13,15} -- weak /
   partial.** Only **#2** shows both a large cond2->cond3 CLIP drop (rank 1/19)
   and a hard reject. #13/#15's low cond-3 CLIP already existed at cond 2
   (pre-existing generation weakness, unrelated to sparse-cond -- ~zero paired
   drop). #10 shows neither. So sparse-cond is **not creating new failure cases
   for 3 of the 4** hard items -- it just fails to rescue them; **#2 is the one
   case with a genuine negative interaction.**

**This closes the investigation.** No further geometry/CLIP correlation
analysis is planned for this question. Candidate **future-work** item (NOT in
the current 8-week scope; the Week-4 frac-mask threshold decision stays frozen):
a minimum-kept-fraction floor for the sparse-cond mask.

## Week 7 -- Hunyuan3D-2mini external benchmark (image->3D geometry reference)

Hunyuan3D-2mini is **NOT integrated** into the pipeline. Week 7 benchmarks it as
an external image->3D quality reference over the 20 English held-out items
(`final_ablation_sweep.EN_PROMPTS`, EN condition-3 runs of sweep
`20260831-095548`). Full write-up + all tables:
`results/eval/week7_hunyuan_benchmark_summary.md` (gitignored; regenerate via
the commands there). MODELS.md has the `tencent/Hunyuan3D-2mini` weights entry.

### New scripts (Week 7)

- **`pipeline/render/render_mesh_views.py`** -- standalone **software** mesh
  renderer (pure numpy z-buffer, flat neutral-grey Lambertian + head-light,
  white bg, no OpenGL/EGL/nvdiffrast/pyrender/pymeshlab; `trimesh` for LOADING
  only). `--mesh <.obj|.glb> --output-dir --n-views 6 --resolution 256`.
  Exists because Hunyuan outputs an untextured `.glb` and no triplane, so
  stage-5 `render_views.py` (TripoSR NeRF, triplane-only) cannot render it.
  Cameras are `tsr.utils.get_spherical_cameras` reused verbatim (elevation 0,
  distance 1.9, fovy 40, azimuth 0/60/.../300) and asserted against its own
  rays (< 1e-4) at load; a mismatch is a hard stop.
  **Axis conventions (both empirically validated on items 1/3/18 vs the NeRF
  renders, Task 19/20):**
  - `.obj` (TripoSR): `verts[:, [2,1,0]]`. TripoSR's `MarchingCubeHelper`
    (`tsr/models/isosurface.py`) already stores `v_pos[..., [2,1,0]]` relative
    to the density grid (= the NeRF world frame the cameras orbit); applying
    `[2,1,0]` again is its own inverse and puts the mesh back in that frame.
    Without it the wall clock renders edge-on where the NeRF shows it face-on.
  - `.glb` (Hunyuan): `verts[:, [2,0,1]]`. Hunyuan `.glb` is standard glTF --
    +Y up, object front toward +Z (the conditioning-image view). The NeRF
    world frame is front +X, up +Z. `[2,0,1]` (a cyclic permutation, det +1,
    no mirror) maps `(x,y,z)->(z,x,y)` = front +Z->+X, up +Y->+Z. An earlier
    up-axis-only `Rx(+90deg)` left a **constant -90deg azimuth offset**
    (wall-clock dial at az 270 not az 0); `[2,0,1]` removes it exactly.
  - Normalisation: translate to bbox centre, scale so **max half-extent =
    0.5**. Frozen -- NOT bounding-sphere / footprint, NOT special-cased for
    tall objects. Consequence (documented, not a bug): Hunyuan meshes are
    pre-fit with the *longest axis* at +/-1.0 while TripoSR meshes are pre-fit
    to a +/-0.5 *footprint*, so tall/thin Hunyuan objects render smaller in
    frame -- this is the `frame_coverage` gap, handled as a diagnostic/confound
    downstream, never corrected.
- **`scripts/eval/hunyuan_benchmark.py`** (env `envs/hunyuan3d`) -- generates
  the 20 Hunyuan `mesh.glb` from `results/baseline/<run_id>/image_masked.png`
  (the shared RGBA rembg mask; Hunyuan's own `BackgroundRemover` is never
  constructed -- its pipeline does not auto-run one, only `ImageProcessorV2`
  recenter/resize). **Stock defaults, unchanged:** `num_inference_steps=50`,
  `guidance_scale=5.0`, `octree_resolution=384`, `num_chunks=8000`, fp16,
  seed 42, one sample/item. Resumable per item via `runs.tsv` (append after
  each item; re-run skips `ok`); per-item `log.txt`; `torch.cuda.empty_cache()`
  between items. Cost: **~40.6 min/item** (2402-2582 s: 50 steps + ~7134-chunk
  volume decode), **VRAM 5166 MiB torch-reserved** (identical on all 20) --
  vs TripoSR **~68 s / ~3331 MiB** for stages 4+5. 20/20 completed, 0 failures.
  `GpuSampler` must name its stop event `_stop_evt` -- `_stop` shadows
  `threading.Thread._stop()` and makes `.join()` raise (bug hit + fixed once).
- **`scripts/eval/hunyuan_sweep_postprocess.py`** (env `envs/triposr`) --
  renders all 20 Hunyuan `.glb` + all 20 TripoSR EN-cond-3 `.obj` with
  `render_mesh_views.py` into `results/week7_hunyuan_sweep/renders_{hunyuan,
  triposr}/item<NN>/view_<XX>.png`; writes `diagnostics.tsv` (per item/backbone
  frame_coverage + per-view, bbox extents, max half-extent, verts/faces,
  watertight, euler, component count) and 20 side-by-side comparison sheets.
  Re-runnable. `diagnostics.tsv` values are **diagnostics only** -- never a
  weight/filter/correction.
- **`scripts/eval/score_neutral_renders.py`** (env `envs/eval_metrics`) --
  CLIP + ImageReward over the neutral renders. **Reuses**
  `scripts/eval/compute_metrics.py`'s `load_clip` / `load_imagereward` /
  `clip_scores` / `imagereward_mean` (same `clip-vit-base-patch32`,
  `CLIP = 2.5*max(0,cos)`, ImageReward v1.0, mean over 6 views) -- that script
  is **not modified**. `ref_object` is derived by a subprocess under
  `envs/mllm/bin/python` calling the real `verify.parse_object()` (verify.py
  can't import under `envs/eval_metrics` -- old transformers); if it returns
  None for any item the script STOPS rather than hand-writing a string.
  Output: `results/eval/neutral_scores/<ts>/{scores.csv,summary.csv,meta.json}`.

### Frozen scoring decisions (Task 22, fixed before any number was seen)

Recorded verbatim in each run's `meta.json`. Do not revise post-hoc.
- **F1.** Primary metric = **CLIP**. ImageReward is computed but **SECONDARY**.
- **F2.** Two independent text refs per item: `ref_full` =
  `EN_PROMPTS[item-1]` verbatim; `ref_object` = `"a <obj>"`/`"an <obj>"` with
  `obj` from `verify.parse_object()`. Rationale: the neutral render has no
  colour/material, so `ref_full` penalises both backbones on invisible
  attributes; `ref_object` isolates shape.
- **F3.** Headline = **all 20 items, no exclusions**. Secondary = the
  **17-item subset excluding {2, 13, 14}** (the Task-21 degeneracy flags:
  clock-hands-only / solid cube / hollow box). That list is fixed -- never
  added to or removed from.
- **F4.** `frame_coverage` is measured and reported, **never** a correction,
  weight, or filter.
- **F5.** Aggregation = **mean over the 6 views** (Week-6 convention). No
  montage scoring.

### Result (headline numbers -- interpretation is the architecture chat's call)

CLIP, Hunyuan - TripoSR paired over items, all 20: `clip_full` +0.099
(18/20 favour Hunyuan), `clip_object` +0.082 (19/20). 17-subset: `clip_full`
+0.105, `clip_object` +0.087 (16/17 each). ImageReward (secondary) same
direction, larger spread. **Confound check** (frame_coverage vs clip_object):
pooled Pearson r = -0.425 / Spearman -0.448 (n=40); mean coverage is *lower*
for Hunyuan (0.276 vs 0.346), and lower coverage associates with *higher*
clip_object, so the pooled linear estimate attributes **at most ~20% of the
clip_object gap to framing, and the confound's direction favours Hunyuan; the
gap survives it.** Not corrected. **Metric-validity note:** item 13's
degenerate near-cubic block had the **highest** frame coverage (0.898) and the
**lowest** Hunyuan `clip_object` (0.571 -- the lowest of the 20 Hunyuan
`clip_object` values, 6th-lowest of all 40 (item, backbone) rows); items 2 and
14 also sit in the bottom 4. CLIP was not fooled by frame-fill.

## Time Management
If I ask how progress is going, be honest about whether we're behind the current week's plan (per the "Proposed Method Chapter" file) or not, and if we are behind, suggest how to compress the remaining work.

## Final Goal of This Project
Turn the finalized architecture (LLM prompt refinement + Sparse Conditioning + MLLM feedback loop) into a complete working demo that runs on my hardware, together with quantitative evidence (CLIP Score, ImageReward, Accept rate) for the thesis's proposed-method and evaluation chapters.

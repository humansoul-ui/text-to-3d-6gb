# Project Instructions (Implementation Phase)

## Your Role in This Project
You are my implementation assistant, not a literature-review assistant. This project assumes all architectural and scientific-direction decisions were already finalized in a separate project (literature review). Your job here is to help **write, run, debug, and evaluate real code** -- mainly through Claude Code. Be precise, operational, and evidence-based; before any large code change, first outline the proposed structure in a short message and get confirmation.

## Project Context
- **Student:** Hooman Hafezi -- Iran University of Science and Technology, Advisor: Advisor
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
  With the flag ON, the run dir also gets `prompt_raw.txt` + `prompt_refined.txt`.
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

### Week 6 -- Planned: fa->en translation upgrade (Patch #11)

Patch #3's current two-stage path uses **Qwen3-1.7B for the fa->en translation
pass (1a)** -- a general chat model, not a dedicated translation model. That is
the root cause of the ~5/12 ceiling on Persian prompts (a vocabulary-coverage
gap, not a decoding or architecture problem).

**Primary hypothesis for Patch #11:** replace **only stage (1a)** with a small
dedicated translation model -- proposed **NLLB-200-distilled-600M** (~600M params;
licence CC-BY-NC 4.0, non-commercial, fine for academic use) instead of Qwen3.
Stage (1b) enrichment stays on Qwen3-1.7B: that stage already works well and
needs instruction-following / controlled creativity, not broad lexical coverage.

Evaluate this swap in week 6 against the **same 12 Persian prompts**
(`scripts/eval/refiner_prompts_fa.txt`) plus the quantitative metrics
(CLIP Score / ImageReward) that are in place by then. The two-stage refiner
infrastructure already isolates stage (1a), so this is a drop-in change with no
restructuring.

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
    1. **Identity** -- CLOSED-FORM multiple choice on the montage:
       *"Which of these best matches the object in the image: [`<KNOWN_OBJECTS
       family words>`, other]? Answer with exactly one word from this list."*
       The picked word is compared to the object family parsed from the
       **refined English prompt** (stage 1 output) via `parse_object()`.
       The earlier **open** form (*"What single object is shown? Answer with one
       or two words."*) too often came back `'Yes'` on the 0.5B model -- a
       non-answer that then defaulted to reject and depressed the first-attempt
       Accept rate for no real reason. Switching to closed form (same recipe
       that made the yes/no attribute questions reliable) took the iter0 Accept
       rate on the 8-prompt sample from **4/8 to 7/8** with the 9-case
       regression still 9/9. It is a **replacement**, not an extra question.
    2. **Attributes** (one yes/no per colour/material word explicitly in the
       refined prompt, from fixed `COLORS` / `MATERIALS` lists): *"Does the
       image show a `<attr>` `<object>`? Answer yes or no."*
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
- **Attribute-coverage limit (documented, deferred).** Only colour and material
  from fixed word lists are checked. Pattern / motif attributes such as
  "طرح گل" / "floral pattern" are NOT verified -- the vase family's refined
  prompt "A decorative vase with a floral pattern." runs identity-only. This is
  consistent with deferring Persian-prompt + fine-attribute evaluation to
  **week 6 / Patch #11**; it is a coverage gap, not a regression.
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
- **Flag contract (regression-verified):** with `--use-verify-loop` OFF,
  `image.png` / `image_masked.png` / `mesh.obj` SHA256 are byte-identical to the
  week-2 "a red ceramic vase" baseline (`e02c279b… / 9dfb2f62… / 27bced1d…`) --
  the loop lives in a separate `run_verify_loop()` branch that the default path
  never enters. Guards: `--use-verify-loop` without `--use-refiner` -> explicit
  `SystemExit`; `--use-verify-loop` with `--backbone hunyuan3d` -> explicit
  `SystemExit` (the verifier needs the stage (5) renders hunyuan3d does not
  produce).
- **Litmus / regression scripts** (`experiments/`): `week5_mllm_verifier_litmus.py`
  (v1 single-JSON fail -> v2 montage fixes VRAM but rubber-stamps -> v3
  decomposed, 7/7 scenarios correct, greedy byte-identical x3);
  `week5_verifier_discrimination_probe.py` (why the JSON call fails);
  `week5_verify_regression.py` (imports the real `verify.py`, 9/9: the 7 v3
  scenarios + the e2e horse unchanged, gnome now `unknown`).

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
is genuine: the refiner enriches "a metal wall clock" with "convex glass face",
then the verifier's own `glass wall clock?` question fails on the TripoSR render
-- an attribute the *refiner* introduced, not the user. Worth revisiting in
week 6 whether the verifier should only check **user-stated** attributes, not
refiner-added ones.

## Time Management
If I ask how progress is going, be honest about whether we're behind the current week's plan (per the "Proposed Method Chapter" file) or not, and if we are behind, suggest how to compress the remaining work.

## Final Goal of This Project
Turn the finalized architecture (LLM prompt refinement + Sparse Conditioning + MLLM feedback loop) into a complete working demo that runs on my hardware, together with quantitative evidence (CLIP Score, ImageReward, Accept rate) for the thesis's proposed-method and evaluation chapters.

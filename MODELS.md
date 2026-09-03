# Manually-placed model files

Model weights are gitignored (`*.safetensors` etc. in `.gitignore`), so they
never enter git history. This file documents where each one has to come from
on a fresh checkout, and flags any that needed a manual, non-automated
download.

## `llava-hf/llava-onevision-qwen2-0.5b-ov-hf`

**Location:** `third_party/llava-onevision-qwen2-0.5b-ov-hf/`

**Status:** placed **manually**, downloaded one file at a time from the
browser (13 files, including `model.safetensors`, ~1.79GB). This was not a
`huggingface_hub`/`transformers` automatic download.

**Why manual:** repeated automatic downloads (`hf_hub_download`, both via the
Xet fast-download path and the plain-HTTP fallback) failed in this tool's
sandbox on this machine -- TLS handshake timeouts / mid-transfer connection
resets against Hugging Face's large-file CDN hosts (`cas-server.xethub.hf.co`,
`cdn-lfs-us-1.hf.co`, `us.aws.cdn.hf.co`), even after the sandbox's network
allowlist was updated. Small metadata/config files consistently succeeded;
only the large weight file reliably failed. This is a known, recurring
characteristic of the WSL2 sandbox on this machine for large downloads, not a
one-off fluke -- expect it to happen again for any other large model file.

**If the project is cloned fresh, this directory will be empty (or absent)
and must be repopulated:**

1. Go to https://huggingface.co/llava-hf/llava-onevision-qwen2-0.5b-ov-hf/tree/main
2. Manually download all 13 files listed there (the browser download UI, not
   `git clone`/`hf download`/`huggingface_hub` -- those are the paths known to
   fail here) into `third_party/llava-onevision-qwen2-0.5b-ov-hf/`.
3. Confirm `scripts/test_llava_load.py` loads it without any network attempt
   (its `MODEL_ID` already points at this local path).

If Hugging Face's CDN becomes reliably reachable from this sandbox in the
future, the automatic path (`MODEL_ID = "llava-hf/llava-onevision-qwen2-0.5b-ov-hf"`,
letting `transformers` download and cache it under
`~/.cache/huggingface/hub/`) is simpler and should be preferred going forward
-- this manual-file setup is a workaround, not the target end state.

## `Qwen/Qwen3-1.7B`  (Prompt Refiner backbone, Patch #3)

**Location:** `third_party/Qwen3-1.7B/`

**Status:** to be placed **manually** from the browser -- same known WSL2
large-download failure pattern as the LLaVA weights above (the
`model-00001-of-00002.safetensors` shard is ~3.44 GB and the HF CDN large-file
hosts drop the transfer from inside this sandbox). Small config/tokenizer files
would succeed automatically, the big shard will not, so download the whole
folder by hand.

**Confirmed identifiers** (checked against the HF model page/API on
2026-08-28): repo id `Qwen/Qwen3-1.7B`, `model_type: qwen3`,
arch `Qwen3ForCausalLM`, native dtype bf16, `transformers_version: 4.51.0`
minimum. Loaded here in **fp16** (`torch_dtype=torch.float16`), no
quantisation.

**On a fresh checkout, repopulate `third_party/Qwen3-1.7B/`:**

1. Open https://huggingface.co/Qwen/Qwen3-1.7B/tree/main
2. Download these files (browser UI, not `git clone` / `hf download` /
   `huggingface_hub` -- those are the paths known to fail here) into
   `third_party/Qwen3-1.7B/`:
   - `config.json`
   - `generation_config.json`
   - `model-00001-of-00002.safetensors`   (~3.44 GB)
   - `model-00002-of-00002.safetensors`   (~0.62 GB)
   - `model.safetensors.index.json`
   - `tokenizer.json`
   - `tokenizer_config.json`
   - `vocab.json`
   - `merges.txt`
   - `LICENSE`, `README.md`   (optional, nice to have)
3. Verify: `envs/refiner/bin/python scripts/test_refiner_litmus.py`
   (loads from this local path -- `refine.py` / the litmus test resolve
   `third_party/Qwen3-1.7B` by default; `REFINER_MODEL_ID` env var overrides).

Automatic path to prefer if the CDN ever becomes reachable here:
`REFINER_MODEL_ID="Qwen/Qwen3-1.7B"` and let `transformers` cache it under
`~/.cache/huggingface/hub/`.

## `facebook/nllb-200-distilled-600M`  (isolated fa->en litmus only -- NOT in the pipeline)

**Location:** `third_party/nllb-200-distilled-600M/`

**Used by:** `experiments/nllb_litmus.py` only (env `envs/nllb`). This is a
standalone comparison for the planned Patch #11 fa->en translation upgrade --
it is **not** imported by `scripts/run_baseline.py` or
`pipeline/prompt_refiner/` and does not touch the default pipeline path.

**Status:** to be placed **manually** from the browser -- the weight file is
~2.5 GB, well over the 500 MB manual-download threshold, same known WSL2
large-download failure pattern as the Qwen3 / LLaVA weights above. Small
config/tokenizer files would succeed automatically, the big weight file will
not, so download the whole folder by hand.

**Licence note:** NLLB-200 is **CC-BY-NC 4.0** (non-commercial). Fine for this
academic thesis; would need revisiting for any commercial use.

**On a fresh checkout, repopulate `third_party/nllb-200-distilled-600M/`:**

1. Open https://huggingface.co/facebook/nllb-200-distilled-600M/tree/main
2. Download these files (browser UI, not `git clone` / `hf download` /
   `huggingface_hub` -- the paths known to fail here) into
   `third_party/nllb-200-distilled-600M/`:
   - `config.json`
   - `generation_config.json`
   - `pytorch_model.bin`   (~2.46 GB)   -- or `model.safetensors` if present
   - `tokenizer_config.json`
   - `special_tokens_map.json`
   - `sentencepiece.bpe.model`
   - `tokenizer.json`
3. Staging via `/mnt/d/`: drop the folder at
   `/mnt/d/Downloads/nllb-200-distilled-600M/`, then
   `cp -r /mnt/d/Downloads/nllb-200-distilled-600M third_party/`.
4. Verify: `envs/nllb/bin/python experiments/nllb_litmus.py`
   (resolves `third_party/nllb-200-distilled-600M` by default;
   `NLLB_MODEL_ID` env var overrides).

Automatic path to prefer if the CDN ever becomes reachable here:
`NLLB_MODEL_ID="facebook/nllb-200-distilled-600M"` and let `transformers`
cache it under `~/.cache/huggingface/hub/`.

## `openai/clip-vit-base-patch32`  (CLIP Score, Task 12 -- eval only, NOT in the pipeline)

**Location:** `third_party/clip-vit-base-patch32/`

**Used by:** `scripts/eval/compute_metrics.py` only (env `envs/eval_metrics`).
Read-only metric computation over existing sweep artifacts -- not imported by
`run_baseline.py` or anything in the default pipeline.

**Status:** manual browser download -- the automatic path hit the same known
WSL2 large-file TLS failure (`ReadTimeout ... us.aws.cdn.hf.co`) on the ~605 MB
weight file, exactly like the Qwen3 / LLaVA / NLLB downloads.

**On a fresh checkout, repopulate `third_party/clip-vit-base-patch32/`:**

1. Open https://huggingface.co/openai/clip-vit-base-patch32/tree/main
2. Download (browser UI, not `git clone` / `hf` / `huggingface_hub`):
   - `config.json`
   - `model.safetensors`   (~605 MB)   -- or `pytorch_model.bin`
   - `preprocessor_config.json`
   - `tokenizer_config.json`
   - `vocab.json`
   - `merges.txt`
   - `special_tokens_map.json`
   - `tokenizer.json`   (optional)
3. Stage via `/mnt/d/`: `cp -r /mnt/d/Downloads/clip-vit-base-patch32 third_party/`
4. Verify: `envs/eval_metrics/bin/python scripts/eval/compute_metrics.py`
   (resolves `third_party/clip-vit-base-patch32` by default; `CLIP_MODEL_DIR`
   env var overrides).

## `THUDM/ImageReward` v1.0  (ImageReward metric, Task 12 -- eval only, NOT in the pipeline)

**Location:** `third_party/ImageReward/`

**Used by:** `scripts/eval/compute_metrics.py` only (env `envs/eval_metrics`).

**Status:** manual browser download -- the `ImageReward.pt` weight file is
~1.79 GB, well over the manual-download threshold, same TLS-failure pattern.

**On a fresh checkout, repopulate `third_party/ImageReward/`:**

1. Open https://huggingface.co/THUDM/ImageReward/tree/main
2. Download (browser UI): `ImageReward.pt` (~1.79 GB) and `med_config.json`.
3. Stage via `/mnt/d/`: `cp -r /mnt/d/Downloads/ImageReward third_party/`
4. The BLIP text tower also needs the `bert-base-uncased` **tokenizer** files
   (`vocab.txt` etc., ~250 KB total -- small, usually downloads fine). If that
   also fails, grab them from
   https://huggingface.co/bert-base-uncased/tree/main into
   `~/.cache/huggingface/` or point `TRANSFORMERS_OFFLINE` at a local copy.
5. Verify: `envs/eval_metrics/bin/python scripts/eval/compute_metrics.py`
   (`IMAGEREWARD_DIR` env var overrides `third_party/ImageReward`).

**env `envs/eval_metrics` recreate:** `virtualenv envs/eval_metrics &&
envs/eval_metrics/bin/pip install "setuptools<81" wheel "torch==2.13.0"
torchvision "transformers==4.30.2" "tokenizers<0.14" "huggingface_hub==0.16.4"
"accelerate==0.20.3" timm==0.6.13 clip-anytorch ftfy fairscale &&
envs/eval_metrics/bin/pip install --no-build-isolation image-reward`.
Then patch `ImageReward/__init__.py` to guard `from .ReFL import *` in a
try/except (its training path drags in incompatible datasets/diffusers).
`transformers==4.30.2` is pinned because ImageReward's vendored BLIP imports
`apply_chunking_to_forward` / `find_pruneable_heads_and_indices` from
`transformers.modeling_utils`, both removed in modern transformers.

## `tencent/Hunyuan3D-2mini`  (Image-to-3D alt backbone -- `--backbone hunyuan3d`; week-7 geometry reference only, shape-only)

**Code (vendored repo):** `third_party/Hunyuan3D-2/` -- git clone of
`https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git`, pinned at commit
**`f8db630`** ("Update LICENSE"). Gitignored like `third_party/TripoSR/`
(it is its own git clone; local edits, if any, go to `patches/` -- there are
none for Hunyuan today). `hy3dgen` is installed editable into `envs/hunyuan3d`.

**Weights:** **automatic Hugging Face download** into the shared HF cache
(`~/.cache/huggingface/hub/models--tencent--Hunyuan3D-2mini/`) -- **not** a
manual browser transfer. `pipeline/i23d/generate.py` (`run_hunyuan3d`) and
`scripts/test_hunyuan3d_generate.py` call
`Hunyuan3DDiTFlowMatchingPipeline.from_pretrained("tencent/Hunyuan3D-2mini",
subfolder="hunyuan3d-dit-v2-mini")`, and `huggingface_hub` fetched it
successfully. This is the one model in this project that did **not** hit the
WSL2 large-file TLS failure the four models above document -- the two ~3.6 GB
DiT files came down via the automatic path without intervention. No manual
step is needed on a fresh checkout; first use re-downloads it to the cache.
(Recorded here because Task 18 found MODELS.md had no Hunyuan entry at all.)

- **HF snapshot:** `f90a0f7df7d5e6f71109cf333f6a95a0ae3194a6`
  (`refs/main` at download time).
- **Sub-model used:** `hunyuan3d-dit-v2-mini` only -- the standard
  (non-turbo, non-fast) shape DiT + ShapeVAE + DINOv2-giant image conditioner,
  `FlowMatchEulerDiscreteScheduler`. **Shape-only: no paint/texture/delight
  model is downloaded or used** (`hunyuan3d-paint-*` etc. absent; the repo's
  `hy3dgen/texgen/` source ships with the clone but `custom_rasterizer` is not
  built and no texture weights exist). Hunyuan meshes are therefore untextured
  geometry -- the reason Task 19's neutral-material mesh renderer exists.
- **Files** (`snapshots/f90a0f7.../hunyuan3d-dit-v2-mini/`):

  | file | bytes | approx |
  |---|---|---|
  | `config.yaml` | 1,628 | 1.6 KB |
  | `model.fp16.safetensors` | 3,819,958,234 | 3.56 GiB |
  | `model.fp16.ckpt` | 3,820,332,336 | 3.56 GiB |

  (`.safetensors` and `.ckpt` are the same weights in two formats; blob store
  holds both, ~7.1 GiB total.)

**On a fresh checkout:** nothing to place by hand. Ensure `third_party/Hunyuan3D-2/`
is checked out at `f8db630`
(`git -C third_party/Hunyuan3D-2 clone ... && git checkout f8db630`), then run
any hunyuan3d path once -- `transformers`/`huggingface_hub` will repopulate the
cache. Determinism: always pass `generator=torch.Generator(device="cuda").
manual_seed(42)` (see CLAUDE.md "Evaluation Management").

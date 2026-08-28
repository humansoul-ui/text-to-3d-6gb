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

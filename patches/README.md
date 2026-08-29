# Vendored third-party patches

`third_party/TripoSR` and `third_party/Hunyuan3D-2` are git clones of upstream
repos (each with its own `.git/`), so they are **not** tracked by this
project's git history in the normal way -- git treats them as embedded repos.
Local modifications made directly inside them can be silently lost (e.g. a
fresh `git clone`, or `rm -rf third_party/` followed by re-cloning). Patches
in this directory are the durable, committed record of those modifications.

## `triposr_skimage_marching_cubes.patch`

**What it does:** Replaces `torchmcubes` (the marching-cubes library TripoSR's
`requirements.txt` pins by default) with `skimage.measure.marching_cubes` in
`tsr/models/isosurface.py`, plus the matching `requirements.txt` change.

**Why:** Building `torchmcubes` from source requires the full CUDA Toolkit
(`nvcc` + headers) to be installed system-wide -- not just a CUDA-enabled
`torch` wheel -- because its CMake build does `find_package(Torch)`, which
hard-requires `CUDA_TOOLKIT_ROOT_DIR` whenever the installed `torch` is a
CUDA build (see `CLAUDE.md`). We deliberately don't want the CUDA Toolkit
installed on this machine, so torchmcubes cannot be built here at all -- not
just slower, but a hard failure. `skimage.measure.marching_cubes` is
CPU/numpy-only and needs no compilation.

**Verified correctness:** the `[2,1,0]` axis permute already present in the
original code, applied alone (no face-index reversal), produces a correctly
outward-oriented, watertight mesh -- confirmed via `mesh.volume` sign (not
`trimesh.fix_normals()`, which gave a misleading signal during development;
see the comment left in `isosurface.py` itself for the full story).

### How to re-apply after a fresh clone

```bash
cd ~/projects/thesis-3d-project
rm -rf third_party/TripoSR
git clone https://github.com/VAST-AI-Research/TripoSR.git third_party/TripoSR
git -C third_party/TripoSR apply ../../patches/triposr_skimage_marching_cubes.patch
```

Run this from the project root; the `apply` command's relative path assumes
`third_party/TripoSR` sits at that location. Verify it applied with:

```bash
git -C third_party/TripoSR diff --stat
```

which should show `requirements.txt` and `tsr/models/isosurface.py` modified.

## `triposr_sparse_cond.patch`

**What it does:** Adds an optional `encoder_attention_mask` parameter to
`TSR.forward` in `tsr/system.py` and forwards it into `self.backbone(...)`.
Three lines: `from typing import ... Optional ...`, the new parameter, and the
new kwarg on the `self.backbone` call. Nothing else changes.

**Why:** contribution Patch #2 (Sparse Conditioning, week 4). Background patch
tokens from the rembg mask are removed from the triplane decoder's
cross-attention by an additive large-negative bias on their key columns.
`Transformer1D.forward` already accepts `encoder_attention_mask` (a 2-D
`{1=keep, 0=drop}` mask, converted internally to a `(1 - mask) * -10000` bias
and threaded into all 16 layers' `attn2`). The *only* thing missing upstream
was that `TSR.forward` never passed such a mask through. This patch is that
pass-through and nothing more -- the mask itself is built in
`pipeline/i23d/generate.py` (`run_triposr`, behind `--use-sparse-cond`), not
here. With no mask supplied the call is byte-for-byte identical to stock
TripoSR (regression-checked: `--use-sparse-cond` OFF reproduces the week-2
`mesh.obj` SHA `27bced1d…`).

**Chosen mask form (week-4 litmus, `experiments/week4_sparse_cond_litmus*.py`):**
binary keep-mask at foreground-fraction threshold **0.1** (a 32×32 patch is
kept if >10 % of its area is object, computed by 16×16 pooling the resized
alpha; CLS always kept). Continuous raw-fraction and higher thresholds were
tested and rejected -- see the "Sparse Conditioning (Patch #2)" section in
`CLAUDE.md`.

### How to re-apply after a fresh clone

```bash
cd ~/projects/thesis-3d-project
git -C third_party/TripoSR apply ../../patches/triposr_sparse_cond.patch
```

(apply *after* `triposr_skimage_marching_cubes.patch`; the two touch different
files and do not conflict.) Verify with `git -C third_party/TripoSR diff --stat`
-- it should now also list `tsr/system.py` modified.

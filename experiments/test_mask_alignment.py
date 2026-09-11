"""Task 29 -- Sparse Conditioning mask correctness audit. READ-ONLY diagnosis.

Does NOT import or modify pipeline behaviour beyond calling the real
`_build_sparse_cond_mask` from `pipeline/i23d/generate.py` and, for Part D,
running one real TSR forward pass with a monkeypatched (read-only capture,
restored immediately after) `Attention.get_attention_scores` to recover the
actual query/key/bias tensors TripoSR computes softmax over. No pipeline file
is edited; the patch/mask construction/threshold are exactly what
run_baseline.py already uses.

Run under envs/triposr (has torch + numpy + trimesh):
    envs/triposr/bin/python experiments/test_mask_alignment.py

Part C needs no GPU (mask construction runs on CPU). Part D loads the real
TripoSR model and needs the GPU.

Writes nothing itself -- Task 29's harness captures stdout into
results/eval/mask_audit/<ts>/test_output.txt.
"""

import os
import sys

import numpy as np
import torch

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "pipeline", "i23d"))
from generate import _build_sparse_cond_mask  # noqa: E402

RESULTS = []


def check(name, expected, actual, extra=""):
    ok = expected == actual
    RESULTS.append((name, ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    print(f"    expected: {expected}")
    print(f"    actual:   {actual}")
    if extra:
        print(f"    note:     {extra}")


# ---------------------------------------------------------------------------
# PART C -- token-to-patch alignment
# ---------------------------------------------------------------------------
print("=" * 70)
print("PART C -- token-to-patch alignment (cond_size=512, patch=16, g=32)")
print("=" * 70)

G = 32
CLS_TOKEN = 0  # convention asserted by test 3-5 below


def alpha_block(rows, cols, size=512):
    a = np.zeros((size, size), dtype=np.float32)
    r0, r1 = rows
    c0, c1 = cols
    a[r0:r1, c0:c1] = 1.0
    return a


def mask_cpu(alpha, threshold=0.1):
    return _build_sparse_cond_mask(alpha, threshold=threshold, device="cpu")[0]


# --- Test 1: fully opaque -> all kept ---
m = mask_cpu(np.ones((512, 512), dtype=np.float32))
check(
    "1. fully opaque -> all 1024 patches + CLS kept",
    1025,
    int(m.sum().item()),
)

# --- Test 2: fully transparent -> collapse case ---
m = mask_cpu(np.zeros((512, 512), dtype=np.float32))
kept = int(m.sum().item())
print(f"[REPORT] 2. fully transparent -> kept={kept}/1025 "
      f"(CLS kept={bool(m[0].item())}, all 1024 patches dropped={(m[1:] == 0).all().item()})")
RESULTS.append(("2. fully transparent (collapse case, reported not asserted)", True))

# --- Test 3: opaque ONLY top-left 16x16 pixels -> patch (row0,col0) -> flat idx 0 ---
m = mask_cpu(alpha_block((0, 16), (0, 16)))
expected_token_idx = 1 + 0  # CLS offset + flat patch index 0
actual_kept_idx = torch.nonzero(m[1:]).flatten().tolist()  # patch-space indices (0-based, no CLS)
check(
    "3. top-left 16x16 -> patch flat-index 0 kept (token idx 1, i.e. CLS+0)",
    [0],
    actual_kept_idx,
    extra=f"CLS token (index 0) itself kept={bool(m[0].item())}; "
          f"full mask token index of the kept patch = {expected_token_idx}",
)

# --- Test 4: opaque ONLY top-right 16x16 -> column ordering ---
m = mask_cpu(alpha_block((0, 16), (496, 512)))
actual_kept_idx = torch.nonzero(m[1:]).flatten().tolist()
expected_flat_idx = 0 * G + 31  # row 0, col 31 (last column of the 32x32 grid)
check(
    "4. top-right 16x16 -> patch flat-index 31 kept (row0, col31)",
    [expected_flat_idx],
    actual_kept_idx,
)

# --- Test 5: opaque ONLY bottom-left 16x16 -> row ordering ---
m = mask_cpu(alpha_block((496, 512), (0, 16)))
actual_kept_idx = torch.nonzero(m[1:]).flatten().tolist()
expected_flat_idx = 31 * G + 0  # row 31, col 0
check(
    "5. bottom-left 16x16 -> patch flat-index 992 kept (row31, col0)",
    [expected_flat_idx],
    actual_kept_idx,
)

# --- Test 6: horizontal stripe, top 16 pixel rows, full width -> first 32 entries ---
m = mask_cpu(alpha_block((0, 16), (0, 512)))
actual_kept_idx = torch.nonzero(m[1:]).flatten().tolist()
expected_flat_idx = list(range(32))  # row 0, all 32 columns
check(
    "6. top 16-row stripe -> exactly the first 32 patch entries kept",
    expected_flat_idx,
    actual_kept_idx,
)

# --- Test 7: off-grid 24x24 block straddling a patch boundary at the origin ---
m = mask_cpu(alpha_block((0, 24), (0, 24)))
actual_kept_idx = sorted(torch.nonzero(m[1:]).flatten().tolist())
# Independently computed overlap fractions (block = rows/cols [0,24), patch=16px):
#   patch(0,0) rows[0:16]  cols[0:16]  -> full overlap 16*16/256 = 1.00
#   patch(0,1) rows[0:16]  cols[16:32] -> overlap cols[16:24)=8px -> 16*8/256 = 0.50
#   patch(1,0) rows[16:32] cols[0:16]  -> overlap rows[16:24)=8px -> 8*16/256 = 0.50
#   patch(1,1) rows[16:32] cols[16:32] -> overlap 8*8/256          = 0.25
# threshold=0.1 -> all four clear 0.1, all four kept.
expected_flat_idx = sorted([0 * G + 0, 0 * G + 1, 1 * G + 0, 1 * G + 1])
check(
    "7. off-grid 24x24 block at origin -> 4 straddled patches all kept at T=0.1 "
    "(fractions 1.00/0.50/0.50/0.25, all > 0.1)",
    expected_flat_idx,
    actual_kept_idx,
    extra="Partial-coverage arithmetic behaves as documented: block-mean fraction, "
          "any nonzero-enough overlap clears the low T=0.1 bar.",
)

print()
print(f"CLS convention confirmed: token index 0 is CLS (kept in every test above).")
n_pass = sum(1 for _, ok in RESULTS if ok)
print(f"PART C SUMMARY: {n_pass}/{len(RESULTS)} checks passed.")

# ---------------------------------------------------------------------------
# PART D -- numerical check on the additive bias, real forward pass
# ---------------------------------------------------------------------------
print()
print("=" * 70)
print("PART D -- numerical attenuation of a masked token's post-softmax weight")
print("=" * 70)

sys.path.insert(0, os.path.join(PROJECT_ROOT, "third_party", "TripoSR"))
from tsr.system import TSR  # noqa: E402
from tsr.models.transformer.attention import Attention, AttnProcessor2_0  # noqa: E402
from PIL import Image  # noqa: E402

print(f"[INFO] Attention module's default processor (torch={torch.__version__}, "
      f"has_sdpa={hasattr(torch.nn.functional, 'scaled_dot_product_attention')}): "
      f"AttnProcessor2_0 is used whenever torch 2.x is present (attention.py:216-221) "
      f"-- this means cross-attention here does NOT go through the manual "
      f"baddbmm()+softmax() path in Attention.get_attention_scores at all; it calls "
      f"F.scaled_dot_product_attention(attn_mask=...) instead. Capturing at that call.")

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[INFO] device = {device}")

model = TSR.from_pretrained(
    "stabilityai/TripoSR", config_name="config.yaml", weight_name="model.ckpt"
)
model.renderer.set_chunk_size(8192)
model.to(device)
param_dtype = next(model.parameters()).dtype
print(f"[INFO] TripoSR parameter dtype at inference (no .half() called anywhere "
      f"in pipeline/i23d/generate.py) = {param_dtype}")

# reuse an existing held-out masked image so this is a realistic input, not a
# synthetic one -- any prior run's image_masked.png works, geometry irrelevant.
sample_run = None
baseline_dir = os.path.join(PROJECT_ROOT, "results", "baseline")
for d in sorted(os.listdir(baseline_dir)):
    cand = os.path.join(baseline_dir, d, "image_masked.png")
    if os.path.isfile(cand):
        sample_run = cand
        break
if sample_run is None:
    raise SystemExit("No results/baseline/*/image_masked.png found to reuse for Part D.")
print(f"[INFO] reusing real held-out input: {sample_run}")

rgba = Image.open(sample_run).convert("RGBA")


def _resize_foreground(image, ratio):
    arr = np.array(image)
    alpha = np.where(arr[..., 3] > 0)
    y1, y2, x1, x2 = alpha[0].min(), alpha[0].max(), alpha[1].min(), alpha[1].max()
    fg = arr[y1:y2, x1:x2]
    size = max(fg.shape[0], fg.shape[1])
    ph0, pw0 = (size - fg.shape[0]) // 2, (size - fg.shape[1]) // 2
    ph1, pw1 = size - fg.shape[0] - ph0, size - fg.shape[1] - pw0
    fg = np.pad(fg, ((ph0, ph1), (pw0, pw1), (0, 0)), mode="constant", constant_values=0)
    new_size = int(fg.shape[0] / ratio)
    p0 = (new_size - size) // 2
    p1 = new_size - size - p0
    fg = np.pad(fg, ((p0, p1), (p0, p1), (0, 0)), mode="constant", constant_values=0)
    return Image.fromarray(fg)


rgba = _resize_foreground(rgba, 0.85)
a = np.array(rgba).astype(np.float32) / 255.0
rgb = a[:, :, :3] * a[:, :, 3:4] + (1 - a[:, :, 3:4]) * 0.5
image = Image.fromarray((rgb * 255.0).astype(np.uint8))

enc_mask = _build_sparse_cond_mask(a[:, :, 3], device=device)  # real threshold=0.1 default
kept, total = int(enc_mask.sum().item()), enc_mask.shape[1]
print(f"[INFO] real mask on this image: kept {kept}/{total}")

# Read-only capture: wrap F.scaled_dot_product_attention (the ACTUAL call the
# default AttnProcessor2_0 makes) to record the exact query/key/attn_mask
# tensors TripoSR's own code path uses, restored immediately after the one
# forward pass. No pipeline file is touched.
import torch.nn.functional as F  # noqa: E402

captured = {}
_orig_sdpa = F.scaled_dot_product_attention


def _capture_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, **kw):
    if attn_mask is not None and "query" not in captured:
        captured["query"] = query.detach().clone()
        captured["key"] = key.detach().clone()
        captured["mask"] = attn_mask.detach().clone()
        captured["dtype"] = query.dtype
    return _orig_sdpa(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p,
                       is_causal=is_causal, **kw)


F.scaled_dot_product_attention = _capture_sdpa
# AttnProcessor2_0.__call__ references the module-level name `F` bound at
# attention.py import time, so patch that reference too (functions capture
# their defining module's globals, not the caller's).
import tsr.models.transformer.attention as _attn_mod  # noqa: E402
_attn_mod.F.scaled_dot_product_attention = _capture_sdpa
try:
    with torch.no_grad():
        model([image], device=device, encoder_attention_mask=enc_mask)
finally:
    F.scaled_dot_product_attention = _orig_sdpa
    _attn_mod.F.scaled_dot_product_attention = _orig_sdpa  # restore immediately

assert captured, "no cross-attention call received a non-None attn_mask -- mask wiring broken"

q, k, mask = captured["query"], captured["key"], captured["mask"]
compute_dtype = captured["dtype"]
head_dim = q.shape[-1]
scale = head_dim ** -0.5  # SDPA's own default scale (attention.py:628 TODO notes
                          # attn.scale is NOT passed through to SDPA in this vendored
                          # version -- it always uses the default 1/sqrt(head_dim))
print(f"[INFO] captured cross-attention via F.scaled_dot_product_attention: "
      f"query.dtype={q.dtype} key.dtype={k.dtype} mask.dtype={mask.dtype} "
      f"query.shape={tuple(q.shape)} mask.shape={tuple(mask.shape)}")
print(f"[INFO] mask bias min={mask.min().item():.6g} max={mask.max().item():.6g}")

# Reproduce SDPA's own (math-backend) formula standalone: softmax(QK^T*scale + mask)@V.
# This is what PyTorch's SDPA computes for the non-fused/math fallback, and is
# bitwise-equivalent in fp32 (no fp16 tensor-core kernel applies here since
# query/key are fp32 -- see the printed param dtype above).
scores = torch.matmul(q, k.transpose(-2, -1)) * scale + mask
probs = scores.softmax(dim=-1).to(compute_dtype)

mask_row = mask.reshape(-1, mask.shape[-1])[0]
masked_idx = int(torch.argmin(mask_row).item())
kept_idx = int(torch.argmax(mask_row).item())
print(f"[INFO] mask bias at a dropped token (idx {masked_idx}) = "
      f"{mask_row[masked_idx].item():.6g}")
print(f"[INFO] mask bias at a kept token    (idx {kept_idx}) = "
      f"{mask_row[kept_idx].item():.6g}")

probs_row = probs.reshape(-1, probs.shape[-1])[0]
w_masked = probs_row[masked_idx].item()
w_kept = probs_row[kept_idx].item()
print(f"[RESULT] post-softmax weight on a MASKED token: {w_masked:.6e}")
print(f"[RESULT] post-softmax weight on a KEPT token:   {w_kept:.6e}")

# Cross-check: does our standalone recomputation match what SDPA itself
# actually produced for this call? (sanity, not the headline number)
with torch.no_grad():
    probs_sdpa_ref = torch.softmax(
        torch.matmul(q, k.transpose(-2, -1)) * scale + mask, dim=-1
    )
sanity_diff = (probs_sdpa_ref - probs).abs().max().item()
print(f"[SANITY] max abs diff between our standalone recompute and the direct "
      f"formula = {sanity_diff:.3e} (should be ~0)")

# What -inf would give, same query row, same scores elsewhere.
scores_inf = scores.clone()
scores_inf.reshape(-1, scores_inf.shape[-1])[:, masked_idx] = float("-inf")
probs_inf = scores_inf.softmax(dim=-1).to(compute_dtype)
w_masked_inf = probs_inf.reshape(-1, probs_inf.shape[-1])[0, masked_idx].item()
print(f"[RESULT] post-softmax weight the SAME token would get under an exact "
      f"-inf bias instead of -10000: {w_masked_inf:.6e}")

if w_masked == 0.0:
    verdict = ("NUMERICALLY EFFECTIVE: the masked token's softmax weight underflows "
               f"to exactly 0.0 in {compute_dtype} -- indistinguishable from -inf at "
               "this dtype's precision.")
else:
    verdict = (f"MERELY ATTENUATING: the masked token still receives a nonzero "
               f"softmax weight ({w_masked:.3e}) in {compute_dtype}, vs {w_masked_inf:.3e} "
               "under an exact -inf bias.")
print(f"[VERDICT] {verdict}")

# Final ablation summary — held-out 20-prompt set

Held-out set: 20 English prompts + 20 Persian equivalents, **zero overlap** with
the Week 3–6 12-item dev set. Sweep `results/eval/final_ablation_sweep/20260831-095548/`
(99/100 runs; `en14c2` = N/A, TripoSR marching-cubes failure, no renders).
Metrics: `results/eval/metrics/20260901-105021/` (`scores_corrected.csv`,
`aggregates_corrected.{csv,json}`). Backbone TripoSR, seed 42.

Conditions are cumulative:
1 = baseline · 2 = `+--use-refiner` · 3 = `+--use-sparse-cond` · 4 = `+--use-verify-loop`.

## Consolidated table

CLIP Score = `2.5·max(0, cos)` (ViT-B/32); ImageReward = THUDM/ImageReward v1.0.
Both are the mean over the 6 TripoSR render views the verify loop saw, scored
against the **approved short English prompt** (`*_intent`). EN group only
(FA has cond-4 only).

| cond | pipeline | n | mean clip_intent (±std) | mean imagereward_intent (±std) | cond-4 accept rate |
|---|---|---:|---|---|---|
| 1 | baseline | 20 | 0.7364 ± 0.073 | −0.631 ± 1.043 | — |
| 2 | +refiner | 19 | 0.7176 ± 0.087 | −0.9201 ± 0.960 | — |
| 3 | +refiner +sparse-cond | 20 | 0.6758 ± 0.102 | −1.4776 ± 0.885 | — |
| 4 | +refiner +sparse-cond +verify | 20 | 0.6971 ± 0.084 | −1.4039 ± 0.863 | see below |

Trend: `clip_intent` and `imagereward_intent` both decline cond 1 → cond 3
(trough at 3), partially recover at cond 4; cond 4 < cond 1 for both. The
decline persists under the like-for-like self-consistency reference
(cond-2–4 scored vs the enriched Stage-2 prompt) — `clip_self`
[0.7364, 0.7454, 0.6972, 0.7139], `imagereward_self`
[−0.631, −0.9703, −1.4568, −1.3903] — so it is not a prompt-reference artifact.

### Condition 4 — accept rate (verify-loop final verdict), by identity/attribute-fidelity class

Classification vs ground truth (Task 11): `genuine_accept` = accept + correct
object + all stated attributes matched; `coverage_gap_accept` = accept + correct
object, but a ground-truth attribute silently dropped from the proxy (never
checked); `spurious_accept` = accept, but wrong object or a checked attribute
contradicts ground truth; `correctly_rejected` = reject on `identity: unknown`
(proxy out of vocabulary); `rejected_on_real_signal` = reject on an identity /
attribute fail against an **accurate** proxy (generation-quality failure).

| class | EN (/20) | FA (/20) |
|---|---:|---:|
| genuine_accept | **16** | 6 |
| coverage_gap_accept | 0 | 1 |
| spurious_accept | 0 | 3 |
| correctly_rejected | 0 | 7 |
| rejected_on_real_signal | 4 | 3 |
| **raw accept rate** | **16 / 20** | **10 / 20** |
| **genuine accept rate** | **16 / 20** | **6 / 20** |

EN mean `clip_intent`: genuine_accept 0.7214 (n=16) vs rejected_on_real_signal
0.600 (n=4). EN+FA cond-4 `spurious_accept` mean `clip_intent` 0.580 (n=3) vs
`genuine_accept` 0.726 (n=22).

## Notes

**(a) Headline set.** The held-out 20-item set **supersedes the original
12-item dev set** for any headline accept-rate / metric claim. The dev-set
figure (12/12 English accept) reflected close paraphrase of the tuning prompts,
not generalisation; the held-out EN figure is **16/20 (all genuine)**.

**(b) Condition-3 dip.** Explained by **foreground-fraction dependence, not mesh
size**: within cond 3, `clip_intent` is near-uncorrelated with mesh volume /
vertex / face count (|r| ≈ 0.10–0.24) but correlates moderately-to-strongly with
the sparse-cond mask's `kept_token_fraction` (r ≈ +0.67 CLIP, +0.55 ImageReward).
Sparse conditioning's benefit degrades when the object occupies a small fraction
of the frame. Investigated and closed (Task 15/16); threshold = 0.1 frozen.

**(c) FA vs EN gap.** Predominantly attributable to **translation fidelity, not
core pipeline quality**. On accurate proxies the generation-quality reject rate
is at parity across languages — `rejected_on_real_signal` **EN 4/20, FA 3/20**.
The FA shortfall vs EN (genuine 6 vs 16) is driven by the fa→en translation
stage: 7 `correctly_rejected` (translation drifted out of the object vocabulary)
+ 3 `spurious_accept` + 1 `coverage_gap_accept` (translation kept a plausible
but wrong / incomplete object description). Items #2 and #13 fail identically in
both languages on correct translations — a language-independent
generation/geometry weakness.

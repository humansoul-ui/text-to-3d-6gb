# Errata for older documents

Early notes (CLAUDE.md, MODELS.md and some files in docs/evidence) were written while the work was in progress. Later audits corrected the statements below; if an older document disagrees with this list, this list is right.

1. The sparse-conditioning mask is binary: patch_keep = (frac > threshold), with threshold 0.1 everywhere. A continuous-mask variant was tried (experiments/week4_sparse_cond_litmus_continuous.py) and rejected; it was never wired into the pipeline.
2. Masked tokens receive an additive bias of -1e4 that reaches attention through F.scaled_dot_product_attention. The measured post-softmax weight of a masked token is exactly 0 in fp32.
3. MAX_VERIFY_ITERS = 2 means two attempts, i.e. at most one regeneration (older text says "2-3 iterations").
4. In English condition 4 the inspector rejected 7 of 20 prompts at the first attempt (items 2, 9, 10, 13, 14, 15, 17), not 6.
5. The 2x3 montage given to LLaVA-OneVision-0.5B costs 2730 prompt tokens; the figure of about 1500 applied to the discarded six-separate-images design.
6. The correlation r = +0.67 between kept-token fraction and CLIP intent is between prompts. A within-prompt threshold sweep (0.0 to 0.4) showed no effect, so it is not evidence that keeping more tokens helps.
7. The seed-noise reference is 0.047 (20 prompts x 6 seeds, 95% CI 0.035 to 0.061), superseding 0.056 (5 x 4).
8. Commit hashes quoted in older documents belong to the pre-release history; see COMMIT_MAP.md.

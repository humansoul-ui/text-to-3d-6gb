#!/usr/bin/env bash
# Week-5 step 3: first-attempt (iter0) Accept rate of the MLLM verifier loop on
# natural English prompts from known object families. NOT a statistical figure
# (that is week 6-7 with CLIP Score / ImageReward) -- just a sample so the
# reject/regenerate path has a meaningful denominator.
#
#   bash scripts/eval/verify_accept_rate.sh
#
# Each run: scripts/run_baseline.py --use-refiner --use-verify-loop <prompt>.
# Per-run stdout is kept under results/eval/verify_week5/<ts>/.
set -u
cd "$(dirname "$0")/../.."

PROMPTS=(
  "a red ceramic vase"
  "a wooden chair"
  "a decorative wall clock"
  "a mug"
  "a teapot"
  "a blue ceramic teapot"
  "a metal wall clock"
  "a leather chair"
)

TS=$(date +%Y%m%d-%H%M%S)
OUT="results/eval/verify_week5/${TS}"
mkdir -p "$OUT"
echo "accept-rate sweep ${TS}  (${#PROMPTS[@]} prompts)" | tee "$OUT/INDEX.txt"

for p in "${PROMPTS[@]}"; do
  slug=$(echo "$p" | tr ' ' '-')
  echo "=== $p ===" | tee -a "$OUT/INDEX.txt"
  python3 scripts/run_baseline.py --prompt "$p" --use-refiner --use-verify-loop \
    > "$OUT/${slug}.log" 2>&1
  echo "  exit=$?  -> $OUT/${slug}.log" | tee -a "$OUT/INDEX.txt"
  grep -E "iter[0-9]: (ACCEPT|reject)|FINAL:|iterations run" "$OUT/${slug}.log" \
    | sed 's/^/  /' | tee -a "$OUT/INDEX.txt"
done

echo "DONE -> $OUT" | tee -a "$OUT/INDEX.txt"

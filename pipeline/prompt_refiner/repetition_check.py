"""Shared degenerate-repetition detection for the Prompt Refiner (Patch #3).

Greedy decoding on a small model sometimes gets stuck emitting the same unit
over and over ("A wooden wooden box ...", "ceramic ceramic bowl") or looping a
short phrase. Both scripts/test_refiner_litmus.py (token-id level, backbone
sanity) and pipeline/prompt_refiner/refine.py (word level, defensive fallback)
need the same test, so it lives here once.

The functions take any sequence -- a list of token ids, or a list of words.
"""


def max_consecutive_repeat(seq):
    """Longest run of one identical element repeated back-to-back."""
    best = cur = 1 if seq else 0
    for i in range(1, len(seq)):
        cur = cur + 1 if seq[i] == seq[i - 1] else 1
        best = max(best, cur)
    return best


def has_ngram_loop(seq, n=3, k=3):
    """True if some n-gram repeats back-to-back at least k times (loop signature)."""
    if len(seq) < n * k:
        return False
    for i in range(len(seq) - n * k + 1):
        block = seq[i:i + n]
        if all(seq[i + j * n:i + (j + 1) * n] == block for j in range(k)):
            return True
    return False


# Short function words that legitimately double in English ("had had", "that
# that") -- do not treat a repeat of these as degenerate.
_TRIVIAL = {
    "a", "an", "the", "of", "to", "in", "on", "at", "is", "it", "as", "and",
    "or", "with", "for", "by", "no",
}


def degenerate_word_repetition(text):
    """Word-level check for refine.py's fallback.

    Returns a short reason string if `text` shows greedy-decoding degeneracy
    (an immediate repeat of a content word, or a looped short phrase), else None.
    """
    words = [w.strip(".,;:!?\"'()[]").lower() for w in text.split()]
    words = [w for w in words if w]
    if not words:
        return None

    # immediate content-word doubling: "wooden wooden", "ceramic ceramic"
    for i in range(1, len(words)):
        if (words[i] == words[i - 1] and len(words[i]) >= 3
                and words[i] not in _TRIVIAL):
            return f"repeated word {words[i]!r}"

    # looped short phrase
    for n in (2, 3):
        if has_ngram_loop(words, n=n, k=3):
            return f"looped {n}-gram"

    return None

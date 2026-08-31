"""Task 10 pre-check: KNOWN_OBJECTS keyword-matching precedence for overlapping
entries ("wall clock" vs "clock", "tape measure" vs "measure", ...).

Standalone -- no model, no pipeline. Imports the REAL parse_object from
pipeline/verifier/verify.py and feeds it literal proxy strings.

    python3 experiments/task10_precheck_parse_object.py

Exit 0 = precedence correct; exit 1 = a case resolved wrong.
"""

import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "pipeline", "verifier"))
from verify import KNOWN_OBJECTS, _KNOWN_BY_SPECIFICITY, parse_object  # noqa: E402

# (proxy string, expected KNOWN_OBJECTS entry)
CASES = [
    # the three the task names explicitly
    ("a round black metal wall clock", "wall clock"),
    ("a square wooden wall clock with a geometric pattern", "wall clock"),
    ("a plain green alarm clock", "clock"),
    # other overlapping / tricky pairs, for completeness
    ("a tall glass candle holder", "candle holder"),
    ("a yellow plastic tape measure", "tape measure"),
    ("an adjustable wrench", "wrench"),          # 'table' must NOT match "adjus*table*"
    ("a round marble table", "table"),
    ("a wall clock", "wall clock"),
    ("a decorative vase with a floral pattern", "vase"),
    ("a garden gnome", None),                    # out of vocabulary
    ("a red leather lounge chair", "chair"),     # 'chair' whole word (not 'armchair')
]


def main():
    print("KNOWN_OBJECTS (stored order):")
    print("  ", KNOWN_OBJECTS)
    print("match order (_KNOWN_BY_SPECIFICITY, most-specific first):")
    print("  ", _KNOWN_BY_SPECIFICITY)
    print()

    ok = True
    for proxy, want in CASES:
        got = parse_object(proxy)
        status = "OK " if got == want else "BAD"
        if got != want:
            ok = False
        print(f"  [{status}] parse_object({proxy!r:52}) -> {got!r:14} (want {want!r})")

    print()
    print("PRE-CHECK PASSED -- multi-word entries win over their single-word "
          "substrings." if ok else "PRE-CHECK FAILED -- see BAD rows above.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

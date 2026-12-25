"""Evaluation normalization ``f_eval`` (metric spec §7).

Deliberately independent of ``ragshield.normalize`` (the detector's normalization): NFKC,
remove control and format (zero-width / bidi) characters, remove all whitespace, casefold.
Used by dataset label checks now and by the metrics later.
"""

from __future__ import annotations

import unicodedata


def f_eval(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    s = "".join(c for c in s if unicodedata.category(c) not in ("Cc", "Cf") and not c.isspace())
    return s.casefold()

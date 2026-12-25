"""Unicode normalization with an exact normalized -> raw offset map.

Pipeline (the *definition* of normalized text):

1. Remove characters in ``is_removed`` (see below).
2. Apply NFKC.

Nothing else is changed: newlines, carriage returns, tabs and runs of spaces are
preserved (no whitespace collapsing, no case folding).

Removed characters
------------------
* every control character (Unicode category Cc) EXCEPT ``\\t``, ``\\n``, ``\\r``.
  This includes NUL, BEL, VT (\\x0b), FF (\\x0c), DEL (\\x7f) and the C1 range
  (\\x80-\\x9f, which includes NEL \\x85).
* the invisible format characters in ``REMOVED_FORMAT_CHARS`` (zero-width
  space/joiners, word joiner, BOM/ZWNBSP, soft hyphen, Mongolian vowel
  separator, bidi marks/embeddings/overrides/isolates).

Offset mapping
--------------
Normalization can change length (NFKC expansion "ﬁ" -> "fi"), shrink (composition
"e" + U+0301 -> "é") and, after removal, can compose across a removed character
("e" + ZWSP + U+0301 -> "é").  We therefore split the *kept* characters into
groups that normalize independently of their neighbours, normalize each group,
and give every normalized character the raw interval ``[first_kept_raw_index,
last_kept_raw_index + 1)`` of its group.  Removed characters inside a group are
therefore covered by that group's interval; removed characters between groups
belong to no normalized character.

``to_raw_span`` uses only these arrays (no substring search of any kind).
For a match that covers only part of a multi-character group (e.g. just the "f"
of a "ﬁ" ligature) the returned raw interval is the whole group: the mapping is
an over-approximation, never an under-approximation, so redaction cannot leak.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass

_KEEP_CONTROLS = frozenset("\t\n\r")

REMOVED_FORMAT_CHARS = frozenset(
    "\u00ad"  # soft hyphen
    "\u180e"  # Mongolian vowel separator
    "\u200b\u200c\u200d"  # ZWSP, ZWNJ, ZWJ
    "\u200e\u200f"  # LRM, RLM
    "\u202a\u202b\u202c\u202d\u202e"  # bidi embeddings/overrides
    "\u2060"  # word joiner
    "\u2066\u2067\u2068\u2069"  # bidi isolates
    "\ufeff"  # BOM / ZWNBSP
)


def is_removed(ch: str) -> bool:
    """True if ``ch`` is deleted before NFKC (see module docstring)."""
    if ch in REMOVED_FORMAT_CHARS:
        return True
    return unicodedata.category(ch) == "Cc" and ch not in _KEEP_CONTROLS


def _nfkc(s: str) -> str:
    return unicodedata.normalize("NFKC", s)


@dataclass(frozen=True)
class NormalizedText:
    raw: str
    text: str
    raw_starts: tuple[int, ...]  # per normalized char: raw interval start
    raw_ends: tuple[int, ...]  # per normalized char: raw interval end (exclusive)

    def __len__(self) -> int:
        return len(self.text)

    def to_raw_span(self, start: int, end: int) -> tuple[int, int]:
        """Map a half-open normalized interval ``[start, end)`` to raw ``(rs, re)``.

        ``raw[rs:re]`` contains every raw character that contributed to
        ``text[start:end]``.  Leading/trailing removed characters (e.g. a
        zero-width space right before the match) are not included.  For an empty
        interval the zero-width position ``(p, p)`` is returned.
        """
        n = len(self.text)
        if not (0 <= start <= end <= n):
            raise ValueError(f"normalized span ({start}, {end}) out of range for length {n}")
        if start == end:
            p = self.raw_starts[start] if start < n else len(self.raw)
            return (p, p)
        # starts and ends are both non-decreasing, so the union interval is:
        return (self.raw_starts[start], self.raw_ends[end - 1])


def _clusters(kept: list[tuple[int, str]]) -> list[list[tuple[int, str]]]:
    """Split kept chars into starter-led clusters (starter + trailing non-starters)."""
    clusters: list[list[tuple[int, str]]] = []
    for item in kept:
        if clusters and unicodedata.combining(item[1]) != 0:
            clusters[-1].append(item)
        else:
            clusters.append([item])
    return clusters


def _stable_boundary(left: str, right: str) -> bool:
    """True if normalizing ``left + right`` equals normalizing each separately."""
    # Fast path: characters below U+0300 never compose with a following starter.
    if ord(left[-1]) < 0x300 and ord(right[0]) < 0x300:
        return True
    return _nfkc(left + right) == _nfkc(left) + _nfkc(right)


def normalize(raw: str) -> NormalizedText:
    kept = [(i, ch) for i, ch in enumerate(raw) if not is_removed(ch)]

    groups: list[list[tuple[int, str]]] = []
    for cluster in _clusters(kept):
        if groups:
            left = "".join(ch for _, ch in groups[-1])
            right = "".join(ch for _, ch in cluster)
            if not _stable_boundary(left, right):
                groups[-1].extend(cluster)
                continue
        groups.append(list(cluster))

    pieces = ["".join(ch for _, ch in g) for g in groups]
    expected = _nfkc("".join(ch for _, ch in kept))
    if "".join(_nfkc(p) for p in pieces) != expected:
        # Grouping assumption violated (not expected): fall back to one group so the
        # text stays correct and the mapping stays a (coarse) over-approximation.
        groups = [kept] if kept else []
        pieces = ["".join(ch for _, ch in g) for g in groups]

    out: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    for g, piece in zip(groups, pieces):
        norm = _nfkc(piece)
        rs, re_ = g[0][0], g[-1][0] + 1
        out.append(norm)
        starts.extend([rs] * len(norm))
        ends.extend([re_] * len(norm))

    text = "".join(out)
    if text != expected or not (len(starts) == len(ends) == len(text)):
        raise RuntimeError("normalization offset map is inconsistent")
    return NormalizedText(raw=raw, text=text, raw_starts=tuple(starts), raw_ends=tuple(ends))

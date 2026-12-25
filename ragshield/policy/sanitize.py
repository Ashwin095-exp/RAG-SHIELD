"""Offset-based sanitizer.

Input: the RAW document text and a list of ``RegionItem`` (span offsets taken
from M1 segmentation, plus an action).  Output: sanitized text and provenance.

Rules (each one is covered by a test):

* Detected text is NEVER located by searching the document for a string.  Only
  integer offsets into the raw text are used.
* Text outside the removed regions is copied verbatim (checked internally).
* A span's *core* is the span with leading/trailing whitespace (``str.isspace``)
  stripped, so whitespace around a removed span is preserved exactly.
* Region ends are extended forward over combining marks (Mn/Me/Mc) and format
  characters (Cf) and region starts backward over combining marks, so a removal
  never leaves a dangling combining character attached to the neighbouring
  text, and never splits a grapheme cluster such that part of it survives.
* Overlapping or exactly adjacent regions are merged; the merged action is DROP
  only when every member is DROP, otherwise REDACT (the less informative
  placeholder never *increases* exposure because both actions remove the text).
* Invalid offsets (out of range, empty or reversed) raise ``ValueError``: the
  pipeline fails closed rather than guessing.
* After planning, ``check_coverage`` verifies that every non-whitespace
  character of every non-KEEP item lies inside a planned region.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from typing import Iterable, Sequence

REDACT = "REDACT"
DROP = "DROP"
DEFAULT_MARKER = "[REDACTED]"

_COMBINING = frozenset({"Mn", "Me", "Mc"})


@dataclass(frozen=True)
class RegionItem:
    """One removal request: ``text[start:end]`` (whole span, incl. whitespace)."""

    start: int
    end: int
    action: str  # REDACT | DROP
    key: str = ""  # opaque identifier (e.g. span index) carried into provenance


@dataclass(frozen=True)
class Region:
    start: int  # raw offsets, after extension and merging
    end: int
    action: str
    keys: tuple[str, ...]


@dataclass(frozen=True)
class Segment:
    kind: str  # "kept" | "marker" | "dropped"
    orig_start: int
    orig_end: int
    out_start: int
    out_end: int


@dataclass(frozen=True)
class SanitizeResult:
    text: str
    regions: tuple[Region, ...]
    segments: tuple[Segment, ...]
    removed_chars: int  # raw characters inside regions (incl. whitespace between merged members)


def core_bounds(text: str, start: int, end: int) -> tuple[int, int] | None:
    """Bounds of ``text[start:end]`` without leading/trailing whitespace; None if all whitespace."""
    a, b = start, end
    while a < b and text[a].isspace():
        a += 1
    while b > a and text[b - 1].isspace():
        b -= 1
    if a >= b:
        return None
    return a, b


def _extend(text: str, a: int, b: int) -> tuple[int, int]:
    n = len(text)
    while b < n and unicodedata.category(text[b]) in (_COMBINING | {"Cf"}):
        b += 1
    while a > 0 and unicodedata.category(text[a]) in _COMBINING:
        a -= 1
    return a, b


def _validate(text: str, item: RegionItem) -> None:
    if item.action not in (REDACT, DROP):
        raise ValueError(f"unknown removal action {item.action!r}")
    if not (0 <= item.start < item.end <= len(text)):
        raise ValueError(
            f"invalid offsets ({item.start}, {item.end}) for text of length {len(text)}"
        )


def plan_regions(text: str, items: Iterable[RegionItem]) -> list[Region]:
    """Validate, strip to cores, extend, sort and merge into disjoint regions."""
    raw: list[tuple[int, int, str, str]] = []
    for it in items:
        _validate(text, it)
        cb = core_bounds(text, it.start, it.end)
        if cb is None:
            continue  # whitespace only: nothing to expose
        a, b = _extend(text, cb[0], cb[1])
        raw.append((a, b, it.action, it.key))
    raw.sort(key=lambda r: (r[0], r[1], r[2], r[3]))
    merged: list[list] = []
    for a, b, act, key in raw:
        if merged and a <= merged[-1][1]:  # overlapping or exactly adjacent
            m = merged[-1]
            m[1] = max(m[1], b)
            m[2].append(act)
            m[3].append(key)
        else:
            merged.append([a, b, [act], [key]])
    return [
        Region(a, b, DROP if all(x == DROP for x in acts) else REDACT, tuple(keys))
        for a, b, acts, keys in merged
    ]


def check_coverage(text: str, items: Sequence[RegionItem], regions: Sequence[Region]) -> None:
    """Raise AssertionError if any non-whitespace char of any item is outside all regions."""
    covered = bytearray(len(text))
    for r in regions:
        for i in range(r.start, r.end):
            covered[i] = 1
    for it in items:
        for i in range(it.start, it.end):
            if not text[i].isspace() and not covered[i]:
                raise AssertionError(f"offset {i} of item ({it.start},{it.end}) would be exposed")


def uncovered_runs(text: str, intervals: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    """Maximal runs of characters not covered by ``intervals`` that contain a non-whitespace char.

    Used to detect "gaps": text no span accounts for (the policy treats them conservatively).
    Pure offset arithmetic; no string search.
    """
    covered = bytearray(len(text))
    for a, b in intervals:
        a = max(0, a)
        b = min(len(text), b)
        for i in range(a, b):
            covered[i] = 1
    runs: list[tuple[int, int]] = []
    i, n = 0, len(text)
    while i < n:
        if covered[i]:
            i += 1
            continue
        j = i
        while j < n and not covered[j]:
            j += 1
        if core_bounds(text, i, j) is not None:
            runs.append((i, j))
        i = j
    return runs


def sanitize(text: str, regions: Sequence[Region], marker: str = DEFAULT_MARKER) -> SanitizeResult:
    """Apply planned (disjoint, sorted) regions to ``text``."""
    out: list[str] = []
    segs: list[Segment] = []
    pos = 0  # raw cursor
    opos = 0  # output cursor
    removed = 0
    prev_end = 0
    for r in regions:
        if r.start < prev_end or r.end <= r.start or r.end > len(text):
            raise ValueError("regions must be sorted, disjoint and in range")
        if r.start > pos:
            piece = text[pos:r.start]
            out.append(piece)
            segs.append(Segment("kept", pos, r.start, opos, opos + len(piece)))
            opos += len(piece)
        if r.action == REDACT:
            out.append(marker)
            segs.append(Segment("marker", r.start, r.end, opos, opos + len(marker)))
            opos += len(marker)
        else:
            segs.append(Segment("dropped", r.start, r.end, opos, opos))
        removed += r.end - r.start
        pos = r.end
        prev_end = r.end
    if pos < len(text):
        piece = text[pos:]
        out.append(piece)
        segs.append(Segment("kept", pos, len(text), opos, opos + len(piece)))
        opos += len(piece)
    result = "".join(out)
    # internal self-check: kept segments are exact copies of raw slices
    for s in segs:
        if s.kind == "kept" and result[s.out_start:s.out_end] != text[s.orig_start:s.orig_end]:
            raise AssertionError("kept segment differs from raw text")
    return SanitizeResult(result, tuple(regions), tuple(segs), removed)

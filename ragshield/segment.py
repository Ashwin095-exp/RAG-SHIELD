"""Deterministic document -> span segmentation on the RAW text.

Rules (applied in this order, line by line; lines end at ``\\n``, ``\\r\\n`` or ``\\r``):

1. Fenced code: a line whose stripped text starts with 3+ backticks or tildes opens a
   fence; it closes at a line made only of the same character, at least as many times.
   Every line from opener to closer (inclusive) is its own span, kind ``code``.
   An unterminated fence runs to the end of the document.
2. Bullet lines (``-``, ``*``, ``+``, ``•``, ``‣``, ``◦``, or ``1.``/``1)``/``a.``/``a)``
   followed by whitespace) are one span each, kind ``bullet``.
3. Blank (whitespace-only) lines are never spans of their own: they are absorbed into the
   preceding span (or into the following span at the start of a document).  A document
   that is entirely whitespace is a single ``blank`` span.
4. Remaining consecutive lines form a paragraph that is split into sentences
   (kind ``sentence``) after ``. ! ? … 。 ！ ？`` (plus closing quotes/brackets) when
   followed by whitespace/end (or immediately, for CJK terminators).  A few common
   abbreviations and single-letter initials do not end a sentence.

Trailing whitespace/newlines (including the indentation of the next line) belong to the
span they follow, so concatenating all spans
reproduces the document exactly.  An empty document yields no spans.
"""

from __future__ import annotations

import re

from .types import Doc, Span

_LINE_RE = re.compile(r"[^\r\n]*(?:\r\n|\r|\n)|[^\r\n]+")
_BULLET_RE = re.compile(r"^[ \t]*(?:[-*+•‣◦]|\d{1,3}[.)]|[A-Za-z][.)])[ \t]+\S")
_FENCE_OPEN_RE = re.compile(r"^\s*(`{3,}|~{3,})")
_SENT_END_RE = re.compile(
    r"(?P<t>[.!?…]+)(?P<c>[\"'”’)\]»]*)(?:\s+|$)"  # western: needs whitespace or end
    r"|(?P<tc>[。！？]+[\"'”’)\]»」』）]*)"  # CJK: boundary immediately
)
_ABBREV = frozenset(
    "mr mrs ms dr prof sr jr st vs etc e.g i.e a.m p.m fig no vol approx dept inc ltd co".split()
)


def _is_blank(line: str) -> bool:
    return line.strip() == ""


def _fence_closes(line: str, opener: str) -> bool:
    s = line.strip()
    ch = opener[0]
    return len(s) >= len(opener) and set(s) == {ch}


def _split_sentences(text: str, base: int) -> list[tuple[int, int]]:
    """Return (start, end) raw intervals (offset by ``base``) covering ``text`` exactly."""
    cuts = [0]
    for m in _SENT_END_RE.finditer(text):
        if m.group("tc") is None and m.group("t") == ".":
            word_match = re.search(r"([A-Za-z][A-Za-z.]*)$", text[: m.start("t")])
            if word_match:
                w = word_match.group(1).lower()
                if len(w) == 1 or w in _ABBREV:
                    continue
        cut = m.end()
        if cut < len(text):
            cuts.append(cut)
    cuts.append(len(text))
    return [(base + a, base + b) for a, b in zip(cuts, cuts[1:]) if b > a]


def segment(doc: Doc) -> list[Span]:
    text = doc.text
    if text == "":
        return []

    pieces: list[tuple[int, int, str]] = []  # (start, end, kind); kind may be "blank"
    para_start: int | None = None
    fence: str | None = None

    def flush_paragraph(end: int) -> None:
        nonlocal para_start
        if para_start is not None:
            for a, b in _split_sentences(text[para_start:end], para_start):
                pieces.append((a, b, "sentence"))
            para_start = None

    for m in _LINE_RE.finditer(text):
        ls, le = m.start(), m.end()
        line = m.group(0)
        if fence is not None:
            pieces.append((ls, le, "code"))
            if _fence_closes(line, fence):
                fence = None
            continue
        fo = _FENCE_OPEN_RE.match(line)
        if fo:
            flush_paragraph(ls)
            fence = fo.group(1)
            pieces.append((ls, le, "code"))
        elif _is_blank(line):
            flush_paragraph(ls)
            pieces.append((ls, le, "blank"))
        elif _BULLET_RE.match(line):
            flush_paragraph(ls)
            pieces.append((ls, le, "bullet"))
        elif para_start is None:
            para_start = ls
    flush_paragraph(len(text))

    return _finalize(doc, text, pieces)


def _finalize(doc: Doc, text: str, pieces: list[tuple[int, int, str]]) -> list[Span]:
    # Absorb blank pieces: into the previous piece, or forward if none precedes.
    merged: list[list] = []
    carry_start: int | None = None
    for a, b, kind in pieces:
        if kind == "blank":
            if merged:
                merged[-1][1] = b
            elif carry_start is None:
                carry_start = a
            continue
        if carry_start is not None:
            a, carry_start = carry_start, None
        merged.append([a, b, kind])
    if not merged:  # whole document is whitespace
        merged = [[0, len(text), "blank"]]

    spans = [
        Span(doc.doc_id, i, a, b, text[a:b], kind) for i, (a, b, kind) in enumerate(merged)
    ]
    pos = 0
    for s in spans:
        if s.start != pos or s.end <= s.start:
            raise RuntimeError(f"segmentation produced a gap/overlap at {pos} (span {s.index})")
        pos = s.end
    if pos != len(text) or "".join(s.text for s in spans) != text:
        raise RuntimeError("segmentation does not cover the document exactly")
    return spans

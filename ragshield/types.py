"""Core data types (M1 scope only: documents and spans).

All offsets are Python ``str`` indices (code points) into the RAW document text.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Doc:
    doc_id: str
    text: str


@dataclass(frozen=True)
class Span:
    """A contiguous slice ``doc.text[start:end]`` of the raw document.

    Invariants (enforced by ``segment`` and checked by tests):
      * ``text == doc.text[start:end]``
      * spans of one document are ordered, non-overlapping and gap-free, so
        ``"".join(s.text for s in spans) == doc.text``
    """

    doc_id: str
    index: int
    start: int
    end: int
    text: str
    kind: str  # "sentence" | "bullet" | "code" | "blank"

    def __post_init__(self) -> None:
        if not (0 <= self.start <= self.end):
            raise ValueError(f"invalid span bounds ({self.start}, {self.end})")
        if len(self.text) != self.end - self.start:
            raise ValueError("span text length does not match its bounds")

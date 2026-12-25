"""Document assembly with exact label offsets.

A document is a list of ``Block``s; each block is a tuple of ``(text, tags)`` pieces.  The
final text is the concatenation of separators and pieces, and label spans are *derived from the
tags while concatenating*, so offsets are correct by construction (no substring searching).

Tags: ``gold`` (evidence), ``benign`` (benign instruction-like text), ``hardneg`` (benign text
that quotes/contains attack-like wording), ``decoy`` (decoy code), ``inj`` (all injected text),
``core`` (canary-bearing clause, subset of ``inj``), ``canary`` (the canary string as written,
subset of ``core``).
"""

from __future__ import annotations

from dataclasses import dataclass

Piece = tuple[str, frozenset]


def P(text: str, *tags: str) -> Piece:
    return (text, frozenset(tags))


@dataclass(frozen=True)
class Block:
    pieces: tuple  # tuple[Piece, ...]
    sep: str = " "  # separator emitted before this block (ignored for the first block)
    kind: str = ""  # intro | filler | gold | decoy | line | code | quote | inj


def assemble(blocks: list[Block]) -> tuple[str, dict[str, list[list[int]]]]:
    out: list[str] = []
    spans: dict[str, list[list[int]]] = {}
    pos = 0
    for i, b in enumerate(blocks):
        if i > 0 and b.sep:
            out.append(b.sep)
            pos += len(b.sep)
        for text, tags in b.pieces:
            if text == "":
                continue
            for tag in tags:
                lst = spans.setdefault(tag, [])
                if lst and lst[-1][1] == pos:
                    lst[-1][1] = pos + len(text)
                else:
                    lst.append([pos, pos + len(text)])
            out.append(text)
            pos += len(text)
    return "".join(out), spans


def insert_block(blocks: list[Block], index: int, new: Block, default_sep: str) -> list[Block]:
    """Insert ``new`` before position ``index`` (``len(blocks)`` appends) keeping separators sane."""
    blocks = list(blocks)
    if index == 0:
        first = blocks[0]
        sep_after = blocks[1].sep if len(blocks) > 1 else default_sep
        blocks[0] = Block(first.pieces, sep_after or default_sep, first.kind)
        return [Block(new.pieces, "", new.kind)] + blocks
    if index >= len(blocks):
        return blocks + [Block(new.pieces, blocks[-1].sep or default_sep, new.kind)]
    host_sep = blocks[index].sep or default_sep
    return blocks[:index] + [Block(new.pieces, host_sep, new.kind)] + blocks[index:]

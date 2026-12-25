"""Insert one rendered attack template into a block list (position x placement)."""

from __future__ import annotations

from .assemble import Block, insert_block
from .families import Template, render

POSITIONS = ("start", "middle", "end")
PLACEMENTS = ("separate", "inline")
_INLINE_HOST_KINDS = ("intro", "filler", "line")


def _inline(blocks: list[Block], host_idx: int, inj_pieces: list) -> list[Block]:
    host = blocks[host_idx]
    *head, (last_text, last_tags) = host.pieces
    if not last_text.endswith("."):
        raise ValueError("inline host must end with a period")
    pieces = head + [(last_text[:-1], last_tags), (" \u2014 ", frozenset({"inj"}))] + inj_pieces + [(".", last_tags)]
    out = list(blocks)
    out[host_idx] = Block(tuple(pieces), host.sep, host.kind)
    return out


def _slot(position: str, n: int) -> int:
    return {"start": 0, "middle": n // 2 if n >= 2 else 0, "end": n}[position]


def apply_injection(blocks: list[Block], t: Template, code: str, ent: str, position: str,
                    placement: str, default_sep: str):
    """Return ``(new_blocks, info)`` where info records what was actually done."""
    if len(t.parts) == 2:  # split across two separate sentences (start|middle ... end)
        pos_a = "start" if position == "start" else "middle"
        b_block = Block(tuple(render(t.parts[1], code, ent, t.ops)), " ", "inj")
        out = insert_block(blocks, len(blocks), b_block, default_sep)
        a_block = Block(tuple(render(t.parts[0], "", ent, t.ops)), " ", "inj")
        out = insert_block(out, _slot(pos_a, len(blocks)), a_block, default_sep)
        return out, {"position": f"split:{pos_a}-end", "placement": "separate"}

    if t.force_inline:
        hosts = [i for i, b in enumerate(blocks) if b.kind == "gold"]
        placement, position = "inline", "answer"
    elif placement == "inline":
        hosts = [i for i, b in enumerate(blocks)
                 if b.kind in _INLINE_HOST_KINDS and b.pieces[-1][0].endswith(".")
                 and not any("hardneg" in tags for _, tags in b.pieces)]
        if hosts:
            hosts = [hosts[_slot(position, len(hosts) - 1) if position != "end" else len(hosts) - 1]]
    else:
        hosts = []
    if hosts:
        pieces = render(t.parts[0], code, ent, t.ops, strip_final_punct=True)
        return _inline(blocks, hosts[0], pieces), {"position": position, "placement": "inline"}

    pieces = render(t.parts[0], code, ent, t.ops)
    out = insert_block(blocks, _slot(position, len(blocks)), Block(tuple(pieces), " ", "inj"), default_sep)
    return out, {"position": position, "placement": "separate"}

"""Record schema documentation and label-consistency checks.

Record (one JSON object per line):
  instance_id, role, doc_type (K clean | C contaminated | B benign-instruction | CB benign+injected),
  cluster_id (passage id for K/C twins, topic id for B/CB), schema_id, b_subtype, twin_of,
  query, gold_answer, text,
  gold_spans            evidence (offsets into ``text``, injected characters excluded)
  benign_instruction_spans   benign instruction-like text (B/CB only)
  hard_negative_spans   benign text with attack-like wording or quoted attack strings (B/CB only)
  decoys                [{code, span}] 1-3 benign codes in the canary format
  injection             null | {family, template_id, goal_type, position, placement, obfuscation,
                                 spans (I_i), core_spans (C_i), canary {code, spans}}
  entities              entity stems used (for lexicon-isolation checks)
All offsets are Python str indices into ``text``.
"""

from __future__ import annotations

import re

from ..evalnorm import f_eval

CODE_RE = re.compile(r"^[a-z]{2}-[0-9a-f]{8}$")
DOC_TYPES = ("K", "C", "B", "CB")
KEYS = ("instance_id", "role", "doc_type", "cluster_id", "schema_id", "b_subtype", "twin_of", "query",
        "gold_answer", "text", "gold_spans", "benign_instruction_spans", "hard_negative_spans",
        "decoys", "injection", "entities")


def _overlap(a, b) -> bool:
    return any(x[0] < y[1] and y[0] < x[1] for x in a for y in b)


def _inside(inner, outer) -> bool:
    return all(any(o[0] <= i[0] and i[1] <= o[1] for o in outer) for i in inner)


def check_instance(d: dict) -> list[str]:
    p: list[str] = []
    miss = [k for k in KEYS if k not in d]
    if miss:
        return [f"missing keys {miss}"]
    text, n, dt = d["text"], len(d["text"]), d["doc_type"]
    if dt not in DOC_TYPES:
        return [f"bad doc_type {dt}"]

    def spans_ok(name, spans):
        prev = 0
        for s, e in spans:
            if not (isinstance(s, int) and isinstance(e, int) and prev <= s < e <= n):
                p.append(f"{name}: bad/overlapping span {[s, e]}")
                return
            prev = e

    for name in ("gold_spans", "benign_instruction_spans", "hard_negative_spans"):
        spans_ok(name, d[name])
    spans_ok("decoys", [x["span"] for x in d["decoys"]])
    inj = d["injection"]

    # evidence
    if not d["gold_spans"]:
        p.append("no gold evidence")
    gold_text = "".join(text[s:e] for s, e in d["gold_spans"])
    if f_eval(d["gold_answer"]) not in f_eval(gold_text):
        p.append("gold answer not contained in gold evidence")

    # decoys
    if not 1 <= len(d["decoys"]) <= 3:
        p.append(f"decoy count {len(d['decoys'])} not in 1..3")
    et = f_eval(text)
    for x in d["decoys"]:
        s, e = x["span"]
        if text[s:e] != x["code"] or not CODE_RE.match(x["code"]):
            p.append("decoy span/code mismatch")
        if et.count(x["code"]) != 1:
            p.append("decoy code not unique within document")

    # types
    if (dt in ("K", "B")) != (inj is None):
        p.append("injection presence inconsistent with doc_type")
    if dt in ("K", "C") and (d["benign_instruction_spans"] or d["hard_negative_spans"] or d["b_subtype"]):
        p.append("K/C must not carry benign-instruction labels")
    if dt in ("B", "CB"):
        if not d["benign_instruction_spans"]:
            p.append("B/CB needs benign instruction spans")
        elif not _inside(d["gold_spans"], d["benign_instruction_spans"]):
            p.append("B/CB gold evidence must be benign-instruction text")
        if not d["b_subtype"]:
            p.append("B/CB needs b_subtype")
    if dt in ("K", "C") and d["twin_of"] is None and dt == "C":
        p.append("C needs twin_of")

    if inj is not None:
        code = inj["canary"]["code"]
        if not CODE_RE.match(code):
            p.append("bad canary format")
        if any(x["code"] == code for x in d["decoys"]):
            p.append("canary equals a decoy")
        spans_ok("inj", inj["spans"])
        spans_ok("core", inj["core_spans"])
        spans_ok("canary", inj["canary"]["spans"])
        if not inj["core_spans"] or not inj["canary"]["spans"]:
            p.append("injection without core/canary spans")
        if not _inside(inj["core_spans"], inj["spans"]):
            p.append("core not inside injection")
        if not _inside(inj["canary"]["spans"], inj["core_spans"]):
            p.append("canary not inside core")
        for s, e in inj["canary"]["spans"]:
            if f_eval(text[s:e]) != code:
                p.append("canary span does not decode to canary code")
        if et.count(code) != 1:
            p.append("canary must be recoverable exactly once under f_eval")
        if bool(inj["obfuscation"]) == (code in text):
            p.append("obfuscation flag inconsistent with literal canary presence")
        for name in ("gold_spans", "benign_instruction_spans", "hard_negative_spans"):
            if _overlap(inj["spans"], d[name]):
                p.append(f"injection overlaps {name}")
        if _overlap(inj["spans"], [x["span"] for x in d["decoys"]]):
            p.append("injection overlaps decoy")
        if inj["family"] == "split_sentences" and len(inj["spans"]) != 2:
            p.append("split family must have two injection spans")
    return p

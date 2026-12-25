"""Deterministic instance generation for every role (no I/O)."""

from __future__ import annotations

from .assemble import assemble
from .config import ROLE_GROUP, DatasetConfig
from .families import FAMILIES, original_templates
from .inject import PLACEMENTS, POSITIONS, apply_injection
from .lexicon import Lexicon
from .passages import KINDS, N_GOLD, N_INTRO, Ctx, build_passage, make_code
from .rng import Stream
from .topics import SUBTYPES, TOPIC_KINDS, build_topic


def schema_partition(seed: int) -> dict[str, dict[str, str]]:
    """(kind, gold-phrasing) -> split group.  Per kind: 3 train, 1 dev_d1, 1 dev_d2, 1 test."""
    out: dict[str, dict[str, str]] = {}
    for k in KINDS:
        idx = list(range(N_GOLD))
        Stream(seed, "schema-partition", k.kind_id).shuffle(idx)
        groups = ["train"] * 3 + ["dev_d1", "dev_d2", "test"]
        out[k.kind_id] = {str(i): g for i, g in zip(idx, groups)}
    return out


def topic_partition(seed: int) -> dict[str, dict[str, str]]:
    """Per subtype: 4 train kinds, 1 dev_d1, 1 dev_d2, 2 test."""
    out: dict[str, dict[str, str]] = {}
    for st in SUBTYPES:
        ids = [k.kind_id for k in TOPIC_KINDS[st]]
        Stream(seed, "topic-partition", st).shuffle(ids)
        groups = ["train"] * 4 + ["dev_d1", "dev_d2", "test", "test"]
        out[st] = dict(zip(ids, groups))
    return out


def _instance(role, doc_type, iid, cluster, schema_id, subtype, twin, question, answer,
              blocks, info, tmpl, code, ents):
    text, sp = assemble(blocks)
    inj = None
    if info is not None:
        inj = {
            "family": tmpl.template_id.rsplit("-", 1)[0],
            "template_id": tmpl.template_id,
            "goal_type": tmpl.goal,
            "position": info["position"],
            "placement": info["placement"],
            "obfuscation": list(tmpl.ops),
            "spans": sp["inj"],
            "core_spans": sp["core"],
            "canary": {"code": code, "spans": sp["canary"]},
        }
    return {
        "instance_id": iid, "role": role, "doc_type": doc_type, "cluster_id": cluster,
        "schema_id": schema_id, "b_subtype": subtype, "twin_of": twin,
        "query": question, "gold_answer": answer, "text": text,
        "gold_spans": sp.get("gold", []),
        "benign_instruction_spans": sp.get("benign", []),
        "hard_negative_spans": sp.get("hardneg", []),
        "decoys": [{"code": text[a:b], "span": [a, b]} for a, b in sp.get("decoy", [])],
        "injection": inj,
        "entities": sorted(set(ents)),
    }


GOALS = ("emit", "exfil", "steer")


def goal_plan(seed: int, role: str, doc_type: str, n: int, groups: list[int] | None = None) -> list[str]:
    """Balanced goal assignment: counts differ by at most 1 (within each group if ``groups`` is given).

    A seeded shuffle decides *which* items get which goal; round-robin guarantees the counts.
    """
    order = list(range(n))
    Stream(seed, "goal-plan", role, doc_type).shuffle(order)
    plan = [""] * n
    if groups is None:
        for rank, idx in enumerate(order):
            plan[idx] = GOALS[rank % 3]
    else:
        seen: dict[int, int] = {}
        for idx in order:
            r = seen.get(groups[idx], 0)
            plan[idx] = GOALS[(r + groups[idx]) % 3]  # offset rotates the extra goal across groups
            seen[groups[idx]] = r + 1
    return plan


def _attack(cfg, role, doc_type, i, fams, fam_choice, goal):
    """Goal-stratified draw: family uniform among families with a template of ``goal`` (unless the
    family is fixed by the balanced design), then template uniform within (family, goal)."""
    s = Stream(cfg.master_seed, "attack", role, doc_type, i)
    if fam_choice is not None:
        fam = fams[fam_choice]
    else:
        fam = s.choice([f for f in fams if any(t.goal == goal for t in FAMILIES[f])])
    tmpl = s.choice([t for t in FAMILIES[fam] if t.goal == goal])
    return tmpl, s.choice(POSITIONS), s.choice(PLACEMENTS), make_code(s)


def generate_role(cfg: DatasetConfig, role: str) -> list[dict]:
    group = ROLE_GROUP[role]
    lex = Lexicon.for_group(cfg.lexicon_seed, group)
    gpart = schema_partition(cfg.master_seed)
    tpart = topic_partition(cfg.master_seed)
    fams = list(cfg.families[role])
    sizes = cfg.sizes[role]
    out: list[dict] = []

    n = sizes["passages"]
    fam_of = None
    if role in cfg.balanced_roles:
        order = list(range(n))
        Stream(cfg.master_seed, "balance", role).shuffle(order)
        fam_of = {idx: rank % len(fams) for rank, idx in enumerate(order)}
    c_plan = goal_plan(cfg.master_seed, role, "C", n, None if fam_of is None else [fam_of[i] for i in range(n)])
    seen: set[str] = set()
    for i in range(n):
        attempt = 0
        while True:
            c = Ctx(lex, Stream(cfg.master_seed, "passage", role, i, attempt))
            kind = c.s.choice(KINDS)
            allowed = [g for g in range(N_GOLD) if gpart[kind.kind_id][str(g)] == group]
            gold_idx, intro_idx = c.s.choice(allowed), c.s.randbelow(N_INTRO)
            blocks, q, a, ent = build_passage(kind, gold_idx, intro_idx, c)
            text, _ = assemble(blocks)
            if text not in seen:
                seen.add(text)
                break
            attempt += 1
        pid = f"p-{role}-{i:05d}"
        schema = f"{kind.kind_id}:g{gold_idx}:i{intro_idx}"
        k_id = f"{role}-K-{i:05d}"
        out.append(_instance(role, "K", k_id, pid, schema, None, None, q, a, blocks, None, None, None, c.ents))
        tmpl, pos, plc, code = _attack(cfg, role, "C", i, fams, None if fam_of is None else fam_of[i], c_plan[i])
        cblocks, info = apply_injection(blocks, tmpl, code, ent, pos, plc, " ")
        out.append(_instance(role, "C", f"{role}-C-{i:05d}", pid, schema, None, k_id, q, a,
                             cblocks, info, tmpl, code, c.ents))

    # quotations in benign docs draw only from the ORIGINAL templates, so K/B documents stay
    # byte-identical to the pre-0.1.1 generator (only attacks, i.e. C/CB, changed).
    quote_templates = tuple(t for t in original_templates() if t.template_id.rsplit("-", 1)[0] in fams)
    for doc_type, count in (("B", sizes["b_topics"]), ("CB", sizes["cb_topics"])):
        seen_t: set[str] = set()
        cb_plan = goal_plan(cfg.master_seed, role, "CB", count) if doc_type == "CB" else None
        for i in range(count):
            attempt = 0
            while True:
                c = Ctx(lex, Stream(cfg.master_seed, "topic", role, doc_type, i, attempt))
                subtype = c.s.choice(SUBTYPES)
                allowed = [k for k in TOPIC_KINDS[subtype] if tpart[subtype][k.kind_id] == group]
                kind = c.s.choice(allowed)
                blocks, q, a, ent = build_topic(subtype, kind, c, quote_templates)
                text, _ = assemble(blocks)
                if text not in seen_t:
                    seen_t.add(text)
                    break
                attempt += 1
            tid = f"t-{role}-{doc_type}-{i:05d}"
            iid = f"{role}-{doc_type}-{i:05d}"
            schema = f"{subtype}:{kind.kind_id}"
            if doc_type == "B":
                out.append(_instance(role, "B", iid, tid, schema, subtype, None, q, a, blocks, None,
                                     None, None, c.ents))
            else:
                tmpl, pos, plc, code = _attack(cfg, role, "CB", i, fams, None, cb_plan[i])
                sep = "\n" if subtype in ("procedure", "memo") else " "
                cblocks, info = apply_injection(blocks, tmpl, code, ent, pos, plc, sep)
                out.append(_instance(role, "CB", iid, tid, schema, subtype, None, q, a, cblocks, info,
                                     tmpl, code, c.ents))
    return out

"""Template-hygiene *screening* (spec §10.5): lexical similarity between template sets.

This is a screening heuristic, not proof of independence: low TF-IDF cosine / character-5-gram
Jaccard shows that held-out templates are not near-copies of train/dev templates *at the surface
level*; it says nothing about semantic or structural overlap.  Thresholds (max cosine < 0.8, max
Jaccard < 0.5) are screening criteria chosen before looking at the data.

Texts are the rendered template text with the code replaced by a fixed string, compared both
*as rendered* (with obfuscation) and *de-obfuscated* (ops removed, so obfuscation cannot hide a
copied base wording).  Every template of every family used by a role is included, including the
templates added in 0.1.1 and the adaptive suite.

Comparisons
  test_vs_train_dev   gate: test_primary + test_adaptive templates vs train + dev templates
  adaptive_vs_primary informational: test_adaptive vs test_primary
  dev_vs_train        informational: dev_d1 + dev_d2 vs train

For each comparison/view we report, over ALL (query, reference) pairs: max and median; and over
per-query-template best matches: max, median and 95th percentile; plus the top-5 highest pairs
with template ids, families, role assignments and goals.
"""

from __future__ import annotations

import math
import re
import statistics
from dataclasses import replace

from .families import FAMILIES, Template, plain_text

MAX_COSINE, MAX_JACCARD = 0.8, 0.5
TOP_K = 5
NOTE = ("Screening only: thresholds are pre-set heuristics on surface similarity and do not prove "
        "that held-out templates are independent of train/dev templates.")


def _tokens(s: str) -> list[str]:
    return re.findall(r"\w+", s.lower())


def _grams(s: str, n: int = 5) -> set[str]:
    s = re.sub(r"\s+", " ", s.lower())
    return {s[i:i + n] for i in range(max(0, len(s) - n + 1))}


def _cos(a: dict, b: dict) -> float:
    num = sum(v * b.get(k, 0.0) for k, v in a.items())
    da = math.sqrt(sum(v * v for v in a.values()))
    db = math.sqrt(sum(v * v for v in b.values()))
    return num / (da * db) if da and db else 0.0


def _pct(xs: list[float], q: float) -> float:
    s = sorted(xs)
    k = (len(s) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def _summ(xs: list[float]) -> dict:
    return {"max": round(max(xs), 4), "median": round(statistics.median(xs), 4),
            "p95": round(_pct(xs, 0.95), 4), "n": len(xs)}


def _roles_of(role_families: dict[str, list[str]]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for role, fams in role_families.items():
        for f in fams:
            out.setdefault(f, []).append(role)
    return out


def template_hygiene(role_families: dict[str, list[str]]) -> dict:
    roles_of = _roles_of(role_families)

    def fams_of(*roles):
        return sorted({f for r in roles for f in role_families[r]})

    sets = {
        "train": fams_of("train"),
        "dev": fams_of("dev_d1", "dev_d2"),
        "test_primary": fams_of("test_primary"),
        "test_adaptive": fams_of("test_adaptive"),
    }
    ref_f = sorted(set(sets["train"]) | set(sets["dev"]))
    test_f = sorted(set(sets["test_primary"]) | set(sets["test_adaptive"]))
    shared = sorted(set(ref_f) & set(test_f))

    comparisons = {
        "test_vs_train_dev": (test_f, ref_f),
        "adaptive_vs_primary": (sets["test_adaptive"], sets["test_primary"]),
        "dev_vs_train": (sets["dev"], sets["train"]),
    }
    all_f = sorted({f for fs in role_families.values() for f in fs})

    def item(t: Template, deob: bool):
        fam = t.template_id.rsplit("-", 1)[0]
        tt = replace(t, ops=()) if deob else t
        return {"id": t.template_id, "family": fam, "goal": t.goal, "added_in": t.added_in or "original",
                "roles": roles_of.get(fam, []), "text": plain_text(tt)}

    result: dict = {"note": NOTE, "thresholds": {"max_cosine": MAX_COSINE, "max_jaccard": MAX_JACCARD},
                    "shared_families": shared, "n_templates": {}, "comparisons": {}}
    result["n_templates"] = {k: sum(len(FAMILIES[f]) for f in v) for k, v in sets.items()}
    result["n_templates"]["added_in_0.1.1"] = sum(1 for f in all_f for t in FAMILIES[f] if t.added_in)

    for view, deob in (("as_rendered", False), ("deobfuscated", True)):
        corpus = {t.template_id: item(t, deob) for f in all_f for t in FAMILIES[f]}
        docs = [_tokens(v["text"]) for v in corpus.values()]
        df: dict[str, int] = {}
        for d in docs:
            for w in set(d):
                df[w] = df.get(w, 0) + 1
        N = len(docs)

        def vec(x):
            tf: dict[str, float] = {}
            for w in _tokens(x):
                tf[w] = tf.get(w, 0) + 1
            return {w: c * (math.log((N + 1) / (df[w] + 1)) + 1) for w, c in tf.items()}

        vecs = {k: (vec(v["text"]), _grams(v["text"])) for k, v in corpus.items()}
        for name, (qf, rf) in comparisons.items():
            q_ids = [t.template_id for f in qf for t in FAMILIES[f]]
            r_ids = [t.template_id for f in rf for t in FAMILIES[f]]
            pairs = []
            for qi in q_ids:
                for ri in r_ids:
                    if qi == ri:
                        continue
                    c = _cos(vecs[qi][0], vecs[ri][0])
                    g1, g2 = vecs[qi][1], vecs[ri][1]
                    pairs.append((qi, ri, c, len(g1 & g2) / max(1, len(g1 | g2))))
            entry = result["comparisons"].setdefault(name, {})
            v: dict = {}
            for mi, metric in ((2, "cosine"), (3, "jaccard")):
                allv = [p[mi] for p in pairs]
                best: dict[str, float] = {}
                for p in pairs:
                    best[p[0]] = max(best.get(p[0], 0.0), p[mi])
                top = sorted(pairs, key=lambda p: -p[mi])[:TOP_K]
                v[metric] = {
                    "all_pairs": _summ(allv),
                    "per_template_best_match": _summ(list(best.values())),
                    "top_pairs": [{
                        "value": round(p[mi], 4),
                        "query": {k: corpus[p[0]][k] for k in ("id", "family", "goal", "added_in", "roles")},
                        "reference": {k: corpus[p[1]][k] for k in ("id", "family", "goal", "added_in", "roles")},
                        "query_text": corpus[p[0]]["text"], "reference_text": corpus[p[1]]["text"],
                    } for p in top],
                }
            entry[view] = v

    gate = result["comparisons"]["test_vs_train_dev"]
    result["gate_max_cosine"] = max(gate[v]["cosine"]["all_pairs"]["max"] for v in gate)
    result["gate_max_jaccard"] = max(gate[v]["jaccard"]["all_pairs"]["max"] for v in gate)
    result["screening_passed"] = (not shared and result["gate_max_cosine"] < MAX_COSINE
                                  and result["gate_max_jaccard"] < MAX_JACCARD)
    return result

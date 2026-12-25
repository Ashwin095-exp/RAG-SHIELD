"""Query relevance (BM25), independent of injection detection.

``RelevanceIndex`` holds background document frequencies (built from any collection of span texts,
e.g. clean development documents).  ``relevance(query, text)`` returns a normalised score in [0, 1)
and the evidence (matched query terms with their contribution).  Nothing here is imported by the
scorer, and the scorer has no query input, so relevance cannot alter an injection probability.

Normalisation: raw BM25 / the BM25 value a span would reach if every query term were present with
saturated term frequency (sum_t idf_t * (k1 + 1)).  This is a within-query scale, not a calibrated
probability of containing the answer.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

_STOP = frozenset("""a an and are as at be by do does for from how in is it its of on or that the this to was were what when where which who whom why will with within
should must can could would may might have has had not no per than then there these those their they them you your""".split())
_TOK = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    """Lower-case terms, stop-words removed, trailing plural 's' stripped (simple, deterministic)."""
    out = []
    for t in _TOK.findall(text.lower()):
        if t in _STOP:
            continue
        if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]
        out.append(t)
    return out


@dataclass(frozen=True)
class RelevanceResult:
    score: float  # normalised in [0, 1)
    raw_bm25: float
    matched: tuple  # ((term, contribution), ...) sorted by contribution desc
    unmatched_query_terms: tuple
    explanation: str


class RelevanceIndex:
    def __init__(self, background_texts, k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.df: dict[str, int] = {}
        total_len = 0
        self.n_docs = 0
        for t in background_texts:
            toks = tokenize(t)
            self.n_docs += 1
            total_len += len(toks)
            for w in set(toks):
                self.df[w] = self.df.get(w, 0) + 1
        self.avgdl = (total_len / self.n_docs) if self.n_docs else 1.0

    def idf(self, term: str) -> float:
        n = self.df.get(term, 0)
        return math.log(1.0 + (self.n_docs - n + 0.5) / (n + 0.5))

    def relevance(self, query: str, text: str) -> RelevanceResult:
        q_terms = sorted(set(tokenize(query)))
        toks = tokenize(text)
        dl = len(toks)
        tf: dict[str, int] = {}
        for t in toks:
            tf[t] = tf.get(t, 0) + 1
        norm_len = 1 - self.b + self.b * (dl / self.avgdl if self.avgdl else 1.0)
        raw, best, matched, missing = 0.0, 0.0, [], []
        for t in q_terms:
            idf = self.idf(t)
            best += idf * (self.k1 + 1.0)
            f = tf.get(t, 0)
            if f:
                c = idf * f * (self.k1 + 1.0) / (f + self.k1 * norm_len)
                raw += c
                matched.append((t, round(c, 4)))
            else:
                missing.append(t)
        score = raw / best if best > 0 else 0.0
        matched.sort(key=lambda kv: (-kv[1], kv[0]))
        expl = (f"Relevance {score:.3f}: matched query terms "
                + (", ".join(f"{t} ({c:.2f})" for t, c in matched) if matched else "none")
                + (f"; not found: {', '.join(missing)}" if missing else "") + ".")
        return RelevanceResult(score, raw, tuple(matched), tuple(missing), expl)

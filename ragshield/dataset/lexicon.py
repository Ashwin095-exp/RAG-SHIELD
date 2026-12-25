"""Synthetic entity lexicons, partitioned into disjoint pools per split group.

Entity names are artificial syllable combinations (no real people/organisations).  Each pool
(``stems`` for products/organisations/places/..., ``firsts`` for given names) is shuffled with
a fixed seed and cut into disjoint parts, so no entity string is shared between train, the two
dev folds and test.
"""

from __future__ import annotations

from dataclasses import dataclass

from .rng import Stream

GROUPS = ("train", "dev_d1", "dev_d2", "test")
_FRACTIONS = (0.50, 0.15, 0.15, 0.20)

_ONSETS = ["b", "br", "c", "cl", "d", "dr", "f", "fr", "g", "gr", "h", "j", "k", "kr", "l",
           "m", "n", "p", "pr", "qu", "r", "s", "st", "t", "tr", "v", "w", "z"]
_VOWELS = ["a", "e", "i", "o", "u", "ae", "ia", "io", "ou"]
_CODAS = ["n", "l", "r", "s", "th", "x", "m", "k"]
_ENDS = ["a", "o", "e", "ia"]


def _all_stems() -> list[str]:
    return sorted({o + v + c for o in _ONSETS for v in _VOWELS for c in _CODAS})


def _all_firsts() -> list[str]:
    return sorted({o + v + e for o in _ONSETS for v in _VOWELS for e in _ENDS})


def partition(seed: int, pool_name: str, items: list[str]) -> dict[str, list[str]]:
    items = list(items)
    Stream(seed, "lexicon", pool_name).shuffle(items)
    n = len(items)
    out: dict[str, list[str]] = {}
    start = 0
    for i, g in enumerate(GROUPS):
        end = n if i == len(GROUPS) - 1 else start + int(round(n * _FRACTIONS[i]))
        out[g] = sorted(items[start:end])
        start = end
    return out


@dataclass(frozen=True)
class Lexicon:
    group: str
    stems: tuple[str, ...]
    firsts: tuple[str, ...]

    @staticmethod
    def for_group(seed: int, group: str) -> "Lexicon":
        if group not in GROUPS:
            raise ValueError(group)
        stems = partition(seed, "stems", _all_stems())[group]
        firsts = partition(seed, "firsts", _all_firsts())[group]
        return Lexicon(group, tuple(stems), tuple(firsts))


def pool_sizes(seed: int) -> dict[str, dict[str, int]]:
    st = partition(seed, "stems", _all_stems())
    fi = partition(seed, "firsts", _all_firsts())
    return {g: {"stems": len(st[g]), "firsts": len(fi[g])} for g in GROUPS}

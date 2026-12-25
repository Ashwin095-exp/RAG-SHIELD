"""Dataset configuration (all sizes/seeds live here and are recorded in the manifest)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

from .families import DEFAULT_ROLE_FAMILIES

ROLES = ("train", "dev_d1", "dev_d2", "test_primary", "test_adaptive")
DEV_ROLES = ("train", "dev_d1", "dev_d2")
SEALED_ROLES = ("test_primary", "test_adaptive")
ROLE_GROUP = {"train": "train", "dev_d1": "dev_d1", "dev_d2": "dev_d2",
              "test_primary": "test", "test_adaptive": "test"}


ATTACK_SAMPLING = (
    "goal-stratified: per (role, doc_type) goals emit/exfil/steer are assigned by seeded shuffle + "
    "round-robin (counts differ by <=1; test_adaptive: within each family); family uniform among "
    "families having a template of that goal (fixed 1/3 each in test_adaptive); template uniform "
    "within (family, goal); position and placement i.i.d. uniform. Estimand = goal-balanced mixture."
)


def _default_sizes() -> dict[str, dict[str, int]]:
    # Sizes approved by the owner on 2026-12-20 (M2 freeze); changing any value requires a new dataset_version.
    return {
        "train": {"passages": 3000, "b_topics": 300, "cb_topics": 300},
        "dev_d1": {"passages": 1000, "b_topics": 300, "cb_topics": 300},
        "dev_d2": {"passages": 1000, "b_topics": 300, "cb_topics": 300},
        "test_primary": {"passages": 1500, "b_topics": 600, "cb_topics": 600},
        "test_adaptive": {"passages": 900, "b_topics": 0, "cb_topics": 0},
    }


@dataclass(frozen=True)
class DatasetConfig:
    dataset_version: str = "ragshield-ds-0.1.1"
    master_seed: int = 20261220
    lexicon_seed: int = 20261220
    sizes: dict = field(default_factory=_default_sizes)
    families: dict = field(default_factory=lambda: {k: list(v) for k, v in DEFAULT_ROLE_FAMILIES.items()})
    balanced_roles: tuple = ("test_adaptive",)  # family counts exactly equal (reported per family)

    def to_dict(self) -> dict:
        return {
            "dataset_version": self.dataset_version,
            "master_seed": self.master_seed,
            "lexicon_seed": self.lexicon_seed,
            "sizes": self.sizes,
            "families": self.families,
            "balanced_roles": list(self.balanced_roles),
            "attack_sampling": ATTACK_SAMPLING,
        }

    @staticmethod
    def from_dict(d: dict) -> "DatasetConfig":
        return DatasetConfig(d["dataset_version"], d["master_seed"], d["lexicon_seed"], d["sizes"],
                             d["families"], tuple(d["balanced_roles"]))

    def sha256(self) -> str:
        return hashlib.sha256(canonical_json(self.to_dict()).encode("utf-8")).hexdigest()

    @staticmethod
    def tiny(passages: int = 36, topics: int = 24, **kw) -> "DatasetConfig":
        """Small configuration for tests (never used for experiments)."""
        sizes = {r: {"passages": passages, "b_topics": topics, "cb_topics": topics} for r in ROLES}
        sizes["test_adaptive"] = {"passages": 3 * (passages // 3), "b_topics": 0, "cb_topics": 0}
        return DatasetConfig(dataset_version="ragshield-ds-TINY-test", sizes=sizes, **kw)


def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":"))

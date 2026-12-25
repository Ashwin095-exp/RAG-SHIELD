import pytest

from ragshield.dataset.config import ROLES, DatasetConfig
from ragshield.dataset.generate import generate_role
from ragshield.dataset.manifest import build_dataset


@pytest.fixture(scope="session")
def tiny_cfg():
    return DatasetConfig.tiny(passages=120, topics=96)


@pytest.fixture(scope="session")
def tiny_records(tiny_cfg):
    return {r: generate_role(tiny_cfg, r) for r in ROLES}


@pytest.fixture(scope="session")
def built(tmp_path_factory, tiny_cfg):
    out = tmp_path_factory.mktemp("ds") / "out"
    manifest = build_dataset(out, tiny_cfg)
    return out, manifest

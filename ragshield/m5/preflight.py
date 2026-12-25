"""Pre-run validation for the final evaluation.  Reads NO sealed record (and never stats or hashes a sealed file).

Everything is checked against the pre-registration (``artifacts/m5_preregistration.json``); all problems are
collected and raised together as ``PreflightError`` BEFORE any sealed access can happen.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Protocol

from ..dataset.config import canonical_json
from ..detect.scorer import Detector
from ..policy.analysis import detector_hash
from ..policy.params import A1Params, A2Params, A3Params, policy_id, thresholds_valid

ENV_TOKEN = "RAGSHIELD_UNLOCK_HELDOUT"
TAG = "m5-protocol-frozen-v1"
LOCK_NAME = "M5_FINAL_RUN.lock"
ACCESS_LOG = "heldout_access.log"
REAL_ROLES = {"E1": "test_primary", "E2": "test_adaptive"}
DRY_ROLES = {"E1": "dev_d1", "E2": "dev_d2"}


class PreflightError(RuntimeError):
    def __init__(self, problems: list[str]):
        self.problems = list(problems)
        super().__init__("preflight failed:\n  - " + "\n  - ".join(self.problems))


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class GitInfo(Protocol):
    def head(self) -> str: ...
    def tag_commit(self, tag: str) -> Optional[str]: ...
    def is_clean(self) -> bool: ...
    def commit_exists(self, sha: str) -> bool: ...
    def is_ancestor(self, a: str, b: str) -> bool: ...


class SubprocessGit:
    def __init__(self, root):
        self.root = str(root)

    def _git(self, *args):
        return subprocess.run(["git", "-C", self.root, *args], capture_output=True, text=True)

    def head(self) -> str:
        return self._git("rev-parse", "HEAD").stdout.strip()

    def tag_commit(self, tag: str) -> Optional[str]:
        r = self._git("rev-parse", "--verify", "--quiet", f"refs/tags/{tag}^{{commit}}")
        return r.stdout.strip() if r.returncode == 0 else None

    def is_clean(self) -> bool:
        return self._git("status", "--porcelain", "--untracked-files=normal").stdout.strip() == ""

    def commit_exists(self, sha: str) -> bool:
        return self._git("cat-file", "-t", sha).stdout.strip() == "commit"

    def is_ancestor(self, a: str, b: str) -> bool:
        return self._git("merge-base", "--is-ancestor", a, b).returncode == 0


@dataclass
class FinalConfig:
    repo_root: Path
    dataset_dir: Path
    out_dir: Path
    prereg_path: Path
    protocol_path: Path
    expect_prereg_sha256: str
    expect_protocol_sha256: str
    expect_token_sha256: Optional[str] = None  # owner-supplied sha256 of the unlock token (real runs only)
    dry_run: bool = False  # development stand-in splits; never touches the sealed-access module
    git: Optional[GitInfo] = None
    detector_path: str = "artifacts/m3_detector.json"
    params_path: str = "artifacts/m4_policy_params.json"

    @property
    def roles(self) -> dict:
        return DRY_ROLES if self.dry_run else REAL_ROLES

    @property
    def lock_path(self) -> Path:
        """One lock per dataset, independent of where the output directory is placed."""
        return Path(self.dataset_dir) / LOCK_NAME


def _params_from_prereg(prereg: dict, alpha: str) -> tuple:
    p = prereg["operating_points"]["parameters_by_alpha"][alpha]
    return A1Params(**p["A1"]["params"]), A2Params(**p["A2"]["params"]), A3Params(**p["A3"]["params"])


def check_preregistration_consistency(cfg: FinalConfig, prereg: dict) -> list[str]:
    """Hash, parameter and manifest checks (no git, no filesystem state of the run)."""
    root = Path(cfg.repo_root)
    problems: list[str] = []
    for rel, h in prereg["artifact_sha256"].items():
        f = root / rel
        if not f.exists() or sha256_file(f) != h:
            problems.append(f"artifact hash mismatch or missing: {rel}")
    for rel, h in prereg["frozen_source_sha256"].items():
        f = root / rel
        if not f.exists() or sha256_file(f) != h:
            problems.append(f"frozen source modified or missing: {rel}")
    # parameters: prereg == artifact, valid, policy ids recomputed
    try:
        art = json.loads((root / cfg.params_path).read_text())
        for a, v in prereg["operating_points"]["parameters_by_alpha"].items():
            if a not in art["selected"] or {c: {"params": x["params"], "policy_id": x["policy_id"]} for c, x in v.items()} != \
                    {c: {"params": x["params"], "policy_id": x["policy_id"]} for c, x in art["selected"][a].items()}:
                problems.append(f"pre-registered parameters differ from the parameter artifact at alpha={a}")
                continue
            try:
                a1, a2, a3 = _params_from_prereg(prereg, a)
            except (TypeError, ValueError) as e:
                problems.append(f"invalid parameters at alpha={a}: {e}")
                continue
            for cond, prm in (("A1", a1), ("A2", a2), ("A3", a3)):
                if policy_id(cond, prm) != v[cond]["policy_id"]:
                    problems.append(f"policy id mismatch for {cond} at alpha={a}")
            if not (thresholds_valid("A2", a2) and thresholds_valid("A3", a3)):
                problems.append(f"threshold ordering violated at alpha={a}")
        if str(prereg["operating_points"]["primary_alpha"]) not in prereg["operating_points"]["parameters_by_alpha"]:
            problems.append("primary alpha has no parameters")
    except (OSError, KeyError, ValueError) as e:
        problems.append(f"cannot validate parameters: {e}")
    try:
        if detector_hash(Detector.load(root / cfg.detector_path)) != prereg["detector_weights_sha256"]:
            problems.append("detector weights/calibration hash mismatch")
    except (OSError, KeyError, ValueError) as e:
        problems.append(f"cannot load detector: {e}")
    # dataset manifest (metadata only)
    try:
        mpath = Path(cfg.dataset_dir) / "manifest.json"
        m = json.loads(mpath.read_text(encoding="utf-8"))
        body = {k: v for k, v in m.items() if k != "manifest_sha256"}
        if hashlib.sha256(canonical_json(body).encode("utf-8")).hexdigest() != m.get("manifest_sha256"):
            problems.append("manifest self-hash mismatch")
        if m.get("manifest_sha256") != prereg["dataset"]["manifest_sha256"]:
            problems.append("manifest_sha256 differs from the pre-registration")
        sealed = {k: v for k, v in m["files"].items() if v.get("sealed")}
        if {k: v["sha256"] for k, v in sealed.items()} != prereg["dataset"]["sealed_file_sha256"]:
            problems.append("sealed file hashes in the manifest differ from the pre-registration")
        if {k: v["records"] for k, v in sealed.items()} != prereg["dataset"]["sealed_record_counts"]:
            problems.append("sealed record counts in the manifest differ from the pre-registration")
        exp = prereg.get("expected_populations")
        if exp is None:
            problems.append("pre-registration lacks expected_populations")
        else:
            for role, pops in exp.items():
                if m["composition"][role]["by_doc_type"] != pops:
                    problems.append(f"manifest population of {role} differs from the pre-registration")
    except (OSError, KeyError, ValueError) as e:
        problems.append(f"cannot validate manifest: {e}")
    return problems


def run_preflight(cfg: FinalConfig) -> dict:
    root = Path(cfg.repo_root)
    problems: list[str] = []
    facts: dict = {"dry_run": cfg.dry_run}
    # pinned documents
    try:
        prereg_sha, protocol_sha = sha256_file(cfg.prereg_path), sha256_file(cfg.protocol_path)
        facts.update(prereg_sha256=prereg_sha, protocol_sha256=protocol_sha)
        if prereg_sha != cfg.expect_prereg_sha256:
            problems.append("pre-registration file hash differs from the value approved by the owner")
        if protocol_sha != cfg.expect_protocol_sha256:
            problems.append("protocol file hash differs from the value approved by the owner")
        prereg = json.loads(Path(cfg.prereg_path).read_text())
    except (OSError, ValueError) as e:
        raise PreflightError([f"cannot read protocol/pre-registration: {e}"])
    if not str(prereg.get("protocol_version", "")).startswith("m5-protocol-"):
        problems.append("unrecognised protocol_version")
    problems += check_preregistration_consistency(cfg, prereg)
    # git
    git = cfg.git or SubprocessGit(root)
    head = git.head()
    facts["head"] = head
    for key, sha in prereg["checkpoints"].items():
        if key.endswith("_tag"):
            continue
        if key == "m2_tag_commit":
            if git.tag_commit(prereg["checkpoints"]["m2_tag"]) != sha:
                problems.append("M2 freeze tag does not point at the frozen commit")
        elif not git.commit_exists(sha) or not git.is_ancestor(sha, head):
            problems.append(f"checkpoint {key} missing or not an ancestor of HEAD")
    if not cfg.dry_run:
        tag_commit = git.tag_commit(TAG)
        facts["tag_commit"] = tag_commit
        if tag_commit is None:
            problems.append(f"tag {TAG} does not exist")
        elif tag_commit != head:
            problems.append(f"HEAD ({head[:12]}) is not the commit of tag {TAG} ({tag_commit[:12]})")
        if not git.is_clean():
            problems.append("working tree is not clean")
        token = os.environ.get(ENV_TOKEN)
        if not token:
            problems.append(f"environment switch {ENV_TOKEN} is not set (the owner supplies it at run time)")
        expected = (cfg.expect_token_sha256 or "").strip().lower()
        if not expected:
            problems.append("the owner-supplied sha256 of the unlock token (--expect-token-sha256) is required for a real run")
        elif token and not hmac.compare_digest(hashlib.sha256(token.encode("utf-8")).hexdigest(), expected):
            problems.append("unlock token does not match the owner-supplied sha256 (--expect-token-sha256)")
        if (Path(cfg.dataset_dir) / ACCESS_LOG).exists():
            problems.append("sealed-access log already exists: the sealed data was accessed before; a rerun is refused")
        if cfg.lock_path.exists():
            problems.append("single-run lock exists: a final run was already started; a rerun is refused")
        if not Path(cfg.out_dir).name.startswith("m5-"):
            problems.append("output directory name must start with 'm5-'")
    else:
        if not Path(cfg.out_dir).name.startswith("dryrun-"):
            problems.append("dry-run output directory name must start with 'dryrun-'")
    if Path(cfg.out_dir).exists():
        problems.append("output directory already exists")
    if os.environ.get("PYTHONHASHSEED") != "0":
        problems.append("PYTHONHASHSEED must be 0")
    if problems:
        raise PreflightError(problems)
    facts["prereg"] = prereg
    return facts

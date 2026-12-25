"""The ONLY read path to sealed data, plus the development read path.

Development code uses ``load_dev`` (refuses sealed roles).  Sealed files are opened only by
``open_heldout`` / ``hash_heldout`` which need (1) the environment switch
``RAGSHIELD_UNLOCK_HELDOUT`` set to a non-empty authorization token and (2) the same token passed
explicitly.  Every access appends ``timestamp, role, sha256, purpose`` to ``heldout_access.log``.
This is a procedural control (it prevents accidents and leaves an audit trail); it is not
cryptographic protection against the person who owns the files.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from .config import DEV_ROLES, SEALED_ROLES

ENV_VAR = "RAGSHIELD_UNLOCK_HELDOUT"
LOG_NAME = "heldout_access.log"


class HeldoutAccessError(PermissionError):
    pass


def read_jsonl(path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_dev(out_dir, role: str) -> list[dict]:
    if role in SEALED_ROLES:
        raise HeldoutAccessError(f"role {role!r} is sealed; development code may not read it")
    if role not in DEV_ROLES:
        raise ValueError(f"unknown role {role!r}")
    return read_jsonl(Path(out_dir) / "dev" / f"{role}.jsonl")


def _authorize(token: str, purpose: str) -> None:
    if not token or not purpose:
        raise HeldoutAccessError("a non-empty authorization token and purpose are required")
    if os.environ.get(ENV_VAR) != token:
        raise HeldoutAccessError(f"environment switch {ENV_VAR} is not set to the authorization token")


def _sealed_path(out_dir, role: str) -> Path:
    if role not in SEALED_ROLES:
        raise ValueError(f"{role!r} is not a sealed role")
    return Path(out_dir) / "heldout" / f"{role}.jsonl"


def _log(out_dir, role: str, sha: str, purpose: str) -> None:
    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with open(Path(out_dir) / LOG_NAME, "a", encoding="utf-8") as f:
        f.write(f"{ts}\t{role}\t{sha}\t{purpose}\n")


def hash_heldout(out_dir, role: str, token: str, purpose: str) -> str:
    _authorize(token, purpose)
    data = _sealed_path(out_dir, role).read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    _log(out_dir, role, sha, "hash-only: " + purpose)
    return sha


def open_heldout(out_dir, role: str, token: str, purpose: str) -> list[dict]:
    _authorize(token, purpose)
    path = _sealed_path(out_dir, role)
    data = path.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    _log(out_dir, role, sha, purpose)
    return [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]

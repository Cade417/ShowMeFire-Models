"""One name for a model, the same on the training PC, on GitHub and on the server.

Contract-mirror discipline (api/core/contract_mirrors.json, pair "model_identity"): this file is byte-identical in
model-training/models/identity.py and api/models/identity.py and imports only the standard library.

Why: each machine used to count its own `X.Y.Z-beta.N`, so the same file was `beta.6` on GitHub and `1.0.1` on the server, a
newer release could carry a lower number, and publishing could land on a tag that already belonged to a different model.
A model's real identity is its checksum, so the name is built from it:

    <family>@<YYYY.MM.DD>-<first 8 hex of sha256>        e.g.  fuel_moisture@2026.11.18-7dd24676

The date is when it was trained (informational; the checksum is what makes the name unique). GitHub tags cannot contain "@",
so the release tag is the same text with "-" in its place:  fuel_moisture-2026.11.18-7dd24676.
Single-file models hash the file; multi-asset bundles hash their assets' checksums in role order.

The bundle checksum format is part of the name, so it must never differ between the two repos (it did for a while: the api copy
was rebuilt on 2026-12-02 with a different format, so one bundle got two names). tests/test_model_identity.py pins the exact value.
"""
from __future__ import annotations

import hashlib
import re
from datetime import date, datetime
from pathlib import Path
from typing import Dict, Optional, Union

IDENTITY_RE = re.compile(r"^(?P<family>[a-z][a-z0-9_]*)@(?P<date>\d{4}\.\d{2}\.\d{2})-(?P<sha8>[0-9a-f]{8})$")
TAG_RE = re.compile(r"^(?P<family>[a-z][a-z0-9_]*)-(?P<date>\d{4}\.\d{2}\.\d{2})-(?P<sha8>[0-9a-f]{8})$")


def sha256_file(path: Union[str, Path]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def bundle_sha256(asset_shas: Dict[str, str]) -> str:
    """One checksum for a multi-asset bundle: sha256 over 'role:sha' lines in role order."""
    text = "\n".join(f"{role}:{asset_shas[role]}" for role in sorted(asset_shas))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _date_text(when: Optional[Union[str, date, datetime]]) -> str:
    if isinstance(when, (date, datetime)):                       # a datetime is a date, so one test covers both
        return when.strftime("%Y.%m.%d")
    if isinstance(when, str) and when.strip():
        match = re.match(r"(\d{4})[-./](\d{2})[-./](\d{2})", when.strip())
        if match:
            return ".".join(match.groups())
    return datetime.now().strftime("%Y.%m.%d")


def make_identity(family: str, sha256: str, when: Optional[Union[str, datetime]] = None) -> str:
    if not re.fullmatch(r"[a-z][a-z0-9_]*", family or ""):
        raise ValueError(f"not a model family name: {family!r}")
    if not re.fullmatch(r"[0-9a-f]{64}", sha256 or ""):
        raise ValueError("sha256 must be 64 lowercase hex characters")
    return f"{family}@{_date_text(when)}-{sha256[:8]}"


def identity_from_file(family: str, path: Union[str, Path], when: Optional[Union[str, datetime]] = None) -> str:
    return make_identity(family, sha256_file(path), when)


def identity_from_assets(family: str, asset_shas: Dict[str, str], when: Optional[Union[str, datetime]] = None) -> str:
    return make_identity(family, bundle_sha256(asset_shas), when)


def to_tag(identity: str) -> str:
    """GitHub release tag for an identity ('@' is not allowed in tags)."""
    if not IDENTITY_RE.match(identity):
        raise ValueError(f"not a model identity: {identity!r}")
    return identity.replace("@", "-", 1)


def from_tag(tag: str) -> Optional[str]:
    """The identity a release tag stands for, or None for an old-style tag such as fuel_moisture-v0.0.1-beta.6."""
    match = TAG_RE.match(tag or "")
    return f"{match['family']}@{match['date']}-{match['sha8']}" if match else None


def same_model(a: str, b: str) -> bool:
    """Two identities (or tags) name the same model when family and checksum prefix agree, whatever the date says."""
    def key(text: str):
        match = IDENTITY_RE.match(text) or TAG_RE.match(text)
        return (match["family"], match["sha8"]) if match else None
    ka, kb = key(a), key(b)
    return ka is not None and ka == kb

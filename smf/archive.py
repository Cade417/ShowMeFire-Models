"""Write a checksummed model archive without replacing a good ZIP on failure."""
import hashlib
import json
import os
import tempfile
import zipfile
from pathlib import Path


def sha256(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1 << 20), b""):
        digest.update(block)
    return digest.hexdigest()


def write_archive(source, destination, manifest):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".zip", delete=False) as handle:
        staged = Path(handle.name)
    try:
        with zipfile.ZipFile(staged, "w", zipfile.ZIP_DEFLATED) as archive:
            for name in manifest["files"]:
                archive.write(source / name, name)
            archive.writestr("release_manifest.json", json.dumps(manifest, indent=1))
        with zipfile.ZipFile(staged) as archive:
            for name, spec in manifest["files"].items():
                with archive.open(name) as stream:
                    if archive.getinfo(name).file_size != spec["bytes"] or sha256(stream) != spec["sha256"]:
                        raise ValueError(f"Release file changed during packaging: {name}")
        os.replace(staged, destination)
    finally:
        staged.unlink(missing_ok=True)

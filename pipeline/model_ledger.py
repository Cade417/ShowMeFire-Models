"""The model ledger: one row per model version, one name for each, one status for where it is.

Before this, "which model is where" was spread over four places that disagreed: this PC's registry (a per-machine counter,
`0.0.1-beta.4`, with every `stable` slot empty), the GitHub releases (old counter tags and new identity tags), the server's
live.json, and the scorecards. The ledger reads all of them into one file and adds nothing of its own to the models.

THE NAME. `<family>@<YYYY.MM.DD>-<sha8>` (models/identity.py), already what releases and live.json use. It is built from the file's
checksum, so the same model has the same name on every machine and a changed file can never keep its name. The old `beta.N` counter
is kept only as a "local version" column for finding things on this PC; nothing should be identified by it.

THE STATUS (one word, derived, never typed in by hand):
    local       trained here and registered in this PC's registry; nothing has left this PC
    published   a GitHub release exists for it (a pre-release is the normal state until the server promotes it)
    live        the server's live.json names it
    retired     it was live and another model has since replaced it
The training PC cannot see the server's shadow test, so "shadow" is not a status here; it shows once live.json says live.

Where the facts come from: `sync_registry` (local, no network), `refresh_remote` (GitHub releases and live.json, needs `gh` signed in;
a failure is reported and the stored facts stay), and `record_published` (called when `smf release` publishes). Everything is
idempotent; running any of them twice changes nothing. The file is <data root>/model_ledger.json.
"""
from __future__ import annotations

import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

SCHEMA = "smf-model-ledger-1"
STATUSES = ("live", "published", "local", "retired")
LEGACY_TAG = re.compile(r"^(?P<family>[a-z][a-z0-9_]*)-v(?P<version>\d+\.\d+\.\d+(?:-beta\.\d+)?)$")


def ledger_path() -> Path:
    import paths
    return Path(paths.DATA_ROOT) / "model_ledger.json"


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load(path: Optional[Path] = None) -> dict:
    path = Path(path) if path else ledger_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"schema": SCHEMA, "updated_at": None, "remote_checked_at": None, "rows": []}
    if data.get("schema") != SCHEMA or not isinstance(data.get("rows"), list):
        return {"schema": SCHEMA, "updated_at": None, "remote_checked_at": None, "rows": []}
    return data


def save(ledger: dict, path: Optional[Path] = None) -> Path:
    path = Path(path) if path else ledger_path()
    ledger["updated_at"] = _now()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(ledger, indent=1), encoding="utf-8")
    temporary.replace(path)
    return path


# --- identity ------------------------------------------------------------------------------------------------

def sha8_of(identity: Optional[str]) -> Optional[str]:
    from models import identity as model_identity
    match = model_identity.IDENTITY_RE.match(identity or "") or model_identity.TAG_RE.match(identity or "")
    return match["sha8"] if match else None


def entry_identity(family: str, entry: dict) -> Optional[str]:
    """The identity of a registry entry: the one stored on it, else rebuilt from its checksum and training date."""
    from models import identity as model_identity
    if entry.get("identity"):
        return entry["identity"]
    when = entry.get("trained_at")
    try:
        assets = entry.get("assets") or {}
        shas = {role: asset["sha256"] for role, asset in assets.items() if isinstance(asset, dict) and asset.get("sha256")}
        if shas and len(shas) == len(assets):
            return model_identity.identity_from_assets(family, shas, when)
        if entry.get("sha256"):
            return model_identity.make_identity(family, entry["sha256"], when)
    except ValueError:
        return None
    return None


def find_row(ledger: dict, family: str, identity: Optional[str] = None, tag: Optional[str] = None, local_version: Optional[str] = None) -> Optional[dict]:
    """The row for this model: same family and checksum prefix, else the same release tag, else the same local version."""
    from models import identity as model_identity
    for row in ledger["rows"]:
        if row["family"] != family:
            continue
        if identity and row.get("identity") and model_identity.same_model(identity, row["identity"]):
            return row
        if tag and (row.get("published") or {}).get("tag") == tag:
            return row
        if local_version and not identity and row.get("local_version") == local_version and not row.get("identity"):
            return row
    return None


def _event(row: dict, kind: str, detail: str = "", at: Optional[str] = None) -> None:
    if not any(e["event"] == kind and e.get("detail", "") == detail for e in row["events"]):
        row["events"].append({"at": at or _now(), "event": kind, **({"detail": detail} if detail else {})})


def new_row(family: str, identity: Optional[str]) -> dict:
    return {"family": family, "identity": identity, "sha256": None, "local_version": None, "trained_at": None, "channel": None,
            "performance": {}, "data_through": None, "frozen_test_id": None, "scorecard": None, "published": None, "status": "local",
            "events": []}


# --- local registry ------------------------------------------------------------------------------------------

def _registry_entries() -> List[Tuple[str, str, dict]]:
    """[(family, channel, entry)] from this PC's registry: the current stable and beta, and every earlier version."""
    from models.versioning import _load_config
    out = []
    for family, entry in sorted(_load_config().items()):
        if not isinstance(entry, dict):
            continue
        for channel in ("stable", "beta"):
            if isinstance(entry.get(channel), dict):
                out.append((family, channel, entry[channel]))
        for old in entry.get("history") or []:
            if isinstance(old, dict):
                out.append((family, "history", old))
    return out


def sync_registry(ledger: dict) -> int:
    """Add or refresh a row for every version in this PC's registry. Returns how many rows were added."""
    added = 0
    for family, channel, entry in _registry_entries():
        identity = entry_identity(family, entry)
        row = find_row(ledger, family, identity=identity, local_version=entry.get("version"))
        if row is None:
            row = new_row(family, identity)
            ledger["rows"].append(row)
            added += 1
        row["identity"] = row.get("identity") or identity
        row["sha256"] = entry.get("sha256") or row.get("sha256")
        row["local_version"] = entry.get("version") or row.get("local_version")
        row["trained_at"] = (entry.get("trained_at") or row.get("trained_at") or "")[:10] or None
        row["channel"] = channel if channel != "history" or not row.get("channel") else row["channel"]
        row["performance"] = entry.get("performance") or row.get("performance") or {}
        meta = entry.get("metadata") or {}
        row["data_through"] = ((meta.get("training_window") or {}).get("end") or row.get("data_through") or "")[:10] or None
        row["frozen_test_id"] = (entry.get("performance") or {}).get("frozen_test_id") or (meta.get("frozen_test") or {}).get("id") or row.get("frozen_test_id")
        _event(row, "trained", f"registered here as {row['local_version']}", at=(entry.get("trained_at") or _now()).replace(" ", "T"))
    return added


def attach_scorecards(ledger: dict, reports: Optional[List[Tuple[str, Path]]] = None) -> None:
    """Attach a head-to-head verdict to the version it was about: a report names its candidate by checksum, so it cannot be
    pinned on the wrong version. Reports with no checksum are left to `smf report`."""
    if reports is None:
        reports = []
        try:
            from pipeline.registry import TRAIN_TARGETS
            reports = [(t.model_type, Path(t.report_path)) for t in TRAIN_TARGETS if t.report_path]
        except Exception:  # noqa: BLE001 - the ledger must work without the pipeline registry
            reports = []
    for family, path in reports:
        try:
            report = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        sha = (report.get("candidate") or {}).get("sha256")
        if not sha:
            continue
        for row in ledger["rows"]:
            if row["family"] == family and row.get("sha256") == sha:
                failed = report.get("failed_gates") or []
                row["scorecard"] = {"verdict": {True: "PASS", False: "FAIL"}.get(report.get("overall_pass"), "no verdict"), "failed_gates": failed,
                                    "summary": report.get("plain_summary"), "generated_at": report.get("generated_at")}


# --- GitHub and the server -----------------------------------------------------------------------------------

def _gh(args: List[str], timeout: int = 90) -> subprocess.CompletedProcess:
    return subprocess.run(["gh", *args], capture_output=True, text=True, timeout=timeout)


def refresh_remote(ledger: dict, repo: Optional[str] = None, run: Callable = _gh, live_record: Optional[Callable] = None) -> Tuple[bool, str]:
    """Read the GitHub releases and the server's live.json into the ledger. (ok, message); a failure changes nothing."""
    import os
    from models import identity as model_identity

    repo = repo or os.getenv("SMF_GITHUB_REPO", "").strip()
    if not repo or "/" not in repo:
        return False, "SMF_GITHUB_REPO is not set (owner/repo), so GitHub was not asked."
    try:
        result = run(["release", "list", "--repo", repo, "--limit", "200", "--json", "tagName,isPrerelease,publishedAt"])
    except (OSError, subprocess.TimeoutExpired) as error:
        return False, f"could not run gh: {error}"
    if result.returncode != 0:
        return False, "gh could not list releases: " + (result.stderr.strip()[:160] or "failed") + " (is `gh auth status` signed in?)"
    releases = json.loads(result.stdout or "[]")
    if live_record is None:
        from pipelines.compare_fuel_moisture import read_live_record
        live_record = lambda: read_live_record(repo, 60, run=run)          # noqa: E731
    try:
        record = live_record()
    except Exception as error:  # noqa: BLE001 - the release list alone is still worth keeping
        record = None
        note = f" (live.json not read: {error})"
    else:
        note = "" if record else " (no live.json yet: live is taken from the release GitHub does not mark as a pre-release)"

    for rel in releases:
        tag = str(rel.get("tagName", ""))
        identity = model_identity.from_tag(tag)
        legacy = LEGACY_TAG.match(tag)
        if not identity and not legacy:
            continue
        family = model_identity.TAG_RE.match(tag)["family"] if identity else legacy["family"]
        row = find_row(ledger, family, identity=identity, tag=tag, local_version=legacy["version"] if legacy else None)
        if row is None:
            row = new_row(family, identity)
            row["local_version"] = legacy["version"] if legacy else None
            row["trained_at"] = (identity or "").split("@")[-1][:10].replace(".", "-") or None
            ledger["rows"].append(row)
        row["published"] = {"tag": tag, "at": str(rel.get("publishedAt", ""))[:10], "prerelease": bool(rel.get("isPrerelease"))}
        _event(row, "published", tag, at=str(rel.get("publishedAt") or _now()))

    for family, entry in ((record or {}).get("families") or {}).items():
        identity = entry.get("identity")
        tag = entry.get("source_release_tag")
        row = find_row(ledger, family, identity=identity, tag=tag)
        if row is None:
            row = new_row(family, identity)
            ledger["rows"].append(row)
        if identity and not row.get("identity"):
            row["identity"] = identity                     # an old-counter release now has its real name
        row["sha256"] = row.get("sha256") or entry.get("sha256")
        _mark_live(ledger, row, f"live.json, server version {entry.get('server_version')}" if entry.get("server_version") else "live.json")
    # With no live.json for a family, the server's own marker is the release that is NOT a pre-release (api/models/live_marker.py).
    named = set(((record or {}).get("families") or {}).keys())
    newest: Dict[str, Tuple[str, str]] = {}
    for rel in releases:
        tag = str(rel.get("tagName", ""))
        match = model_identity.TAG_RE.match(tag) or LEGACY_TAG.match(tag)
        if not match or rel.get("isPrerelease"):
            continue
        family = match["family"]
        if family not in named and str(rel.get("publishedAt", "")) >= newest.get(family, ("", ""))[0]:
            newest[family] = (str(rel.get("publishedAt", "")), tag)
    for family, (_, tag) in newest.items():
        row = find_row(ledger, family, identity=model_identity.from_tag(tag), tag=tag)
        if row is not None:
            _mark_live(ledger, row, "marked live on GitHub (the release is not a pre-release)")
    ledger["remote_checked_at"] = _now()
    derive_statuses(ledger)
    return True, f"{len(releases)} release(s) read" + note


def _mark_live(ledger: dict, row: dict, detail: str) -> None:
    """`row` is the model the server runs for its family; whichever row was live before it is retired."""
    for other in ledger["rows"]:
        if other is not row and other["family"] == row["family"]:
            if other.get("live_marker") or any(e["event"] == "live" for e in other["events"]):
                _event(other, "retired", f"replaced by {display_name(row)}")
            other["live_marker"] = False
    _event(row, "live", detail)
    row["live_marker"] = True


def record_published(ledger: dict, family: str, identity: Optional[str], tag: str) -> None:
    """`smf release` just published this model."""
    row = find_row(ledger, family, identity=identity, tag=tag)
    if row is None:
        row = new_row(family, identity)
        ledger["rows"].append(row)
    row["published"] = {"tag": tag, "at": _now()[:10], "prerelease": True}
    _event(row, "published", tag)
    derive_statuses(ledger)


def note_published(family: str, identity: Optional[str], tag: str) -> None:
    """Called by `smf release` right after a publish: keep the ledger current without anyone running a sync."""
    ledger = load()
    sync_registry(ledger)
    record_published(ledger, family, identity, tag)
    save(ledger)


def derive_statuses(ledger: dict) -> None:
    for row in ledger["rows"]:
        kinds = {e["event"] for e in row["events"]}
        if row.get("live_marker"):
            row["status"] = "live"
        elif "live" in kinds and "retired" in kinds:
            row["status"] = "retired"
        elif row.get("published"):
            row["status"] = "published"
        else:
            row["status"] = "local"


def sync(path: Optional[Path] = None, remote: bool = False, repo: Optional[str] = None) -> Tuple[dict, str]:
    """Load, refresh from the registry (and GitHub when `remote`), save. (ledger, a line about the remote check)."""
    ledger = load(path)
    sync_registry(ledger)
    attach_scorecards(ledger)
    message = ""
    if remote:
        ok, message = refresh_remote(ledger, repo)
        message = ("GitHub: " if ok else "GitHub NOT checked: ") + message
    derive_statuses(ledger)
    save(ledger, path)
    return ledger, message


# --- the identity check ---------------------------------------------------------------------------------------

def identity_agreement(api_root: Optional[Path] = None) -> Optional[str]:
    """A warning when the api repo's copy of models/identity.py names multi-asset models differently from this one (so the same
    bundle would carry a different name on the server), else None. None also when the api checkout is not found."""
    import importlib.util
    import os
    root = Path(api_root or os.getenv("SMF_API_REPO_ROOT") or Path(__file__).resolve().parent.parent.parent / "api")
    theirs = root / "models" / "identity.py"
    if not theirs.is_file():
        return None
    from models import identity as ours
    spec = importlib.util.spec_from_file_location("_api_identity_check", theirs)
    other = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(other)
        sample = {"model": "a" * 64, "thresholds": "b" * 64}
        if ours.bundle_sha256(sample) == other.bundle_sha256(sample):
            return None
    except Exception as error:  # noqa: BLE001
        return f"could not compare with the api copy of models/identity.py ({error})"
    return ("the api repo and this repo compute a multi-asset model's checksum differently, so a bundle (e.g. ensemble_fire_danger) gets a "
            "different name on the server than here. Single-file models such as fuel_moisture are unaffected.")


# --- reading it ---------------------------------------------------------------------------------------------

def display_name(row: dict) -> str:
    return row.get("identity") or (f"{row['family']} {row['local_version']} (old counter name)" if row.get("local_version") else row["family"])


def score_text(row: dict) -> str:
    perf = row.get("performance") or {}
    for key in ("mae", "auc", "brier", "score", "rmse"):
        if isinstance(perf.get(key), (int, float)):
            text = f"{key} {perf[key]:g}"
            if key == "mae" and isinstance(perf.get("mae_balanced"), (int, float)):
                text += f" (balanced {perf['mae_balanced']:g})"
            return text
    return ""


def by_family(ledger: dict) -> Dict[str, List[dict]]:
    order = {name: n for n, name in enumerate(STATUSES)}
    out: Dict[str, List[dict]] = {}
    for row in ledger["rows"]:
        out.setdefault(row["family"], []).append(row)
    for rows in out.values():
        rows.sort(key=lambda r: r.get("trained_at") or (r.get("published") or {}).get("at") or "", reverse=True)   # newest first within a status
        rows.sort(key=lambda r: order.get(r["status"], 9))                    # then live, published, local, retired (stable sort)
    return out


def format_table(ledger: dict, only: Optional[str] = None, show_all: bool = False) -> List[str]:
    lines: List[str] = []
    families = by_family(ledger)
    if only and only not in families:
        return [f"No versions of {only!r} in the ledger yet."]
    for family, rows in sorted(families.items()):
        if only and family != only:
            continue
        shown = rows if (show_all or only) else [r for r in rows if r["status"] != "retired"][:4]
        lines.append(family)
        for row in shown:
            sc = row.get("scorecard")
            bits = [f"{row['status'].upper():9}", display_name(row)]
            pub = row.get("published")
            detail = ", ".join(x for x in (f"trained {row['trained_at']}" if row.get("trained_at") else "", score_text(row),
                                           f"head-to-head {sc['verdict']}" if sc else "",
                                           (f"{'pre-release' if pub['prerelease'] else 'release'} {pub['at']} ({pub['tag']})") if pub else "") if x)
            lines.append("  " + "  ".join(bits) + (f"   {detail}" if detail else ""))
            if only:
                for event in row["events"]:
                    lines.append(f"      {event['at'][:10]}  {event['event']}" + (f"  {event['detail']}" if event.get("detail") else ""))
        hidden = len(rows) - len(shown)
        if hidden > 0:
            lines.append(f"  ... {hidden} older version(s); `smf models {family}` shows all")
    return lines

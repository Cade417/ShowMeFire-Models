"""Check and repair the files this repo shares byte-for-byte with the API repo.

The two repos never import each other. Code both need (feature definitions, rule thresholds) is a "contract
mirror": the same file in both, listed with its SHA-256 in the API's core/contract_mirrors.json. A model trained
against one copy and served by a different one is silently wrong, so drift has to be loud.

    smf mirrors check                        # every pair; exit 1 if any really differs
    smf mirrors sync --from training         # show what would be copied to the API side
    smf mirrors sync --from api --pair fire_escape_features --yes

Line endings are not drift. On Windows git may check a file out with CRLF while the repository, and the Linux
server, hold LF. Both copies are compared, and the recorded checksum is taken, with line endings normalised to
LF, so a pair that differs only in its working-copy line endings is reported as such and passes.
(api/scripts/verify_contract_mirrors.py compares raw bytes, which is right on the server and in CI.)

`sync` needs to be told which side is right: it prints the pairs, the line counts that change and the model
families the change invalidates (they were trained against the old file), and writes nothing without --yes.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import os
from pathlib import Path
from typing import List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
MIRRORS_RELATIVE = Path("core") / "contract_mirrors.json"
OK, LINE_ENDINGS, STALE_RECORD, DIFFER, MISSING = "ok", "line endings only", "recorded checksum is stale", "DIFFERS", "MISSING"
PASSING = (OK, LINE_ENDINGS)


def api_root(explicit: Optional[Path] = None) -> Optional[Path]:
    """The API checkout: --api-root, else SMF_API_REPO_ROOT, else the sibling folder `api`."""
    for candidate in (explicit, os.getenv("SMF_API_REPO_ROOT", "").strip() or None, REPO_ROOT.parent / "api"):
        if candidate and (Path(candidate) / MIRRORS_RELATIVE).is_file():
            return Path(candidate)
    return None


def normalised(data: bytes) -> bytes:
    return data.replace(b"\r\n", b"\n")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def inspect(pair: dict, api: Path, training: Path) -> dict:
    """One pair's state: `status`, and for a real difference how many lines each side adds."""
    api_path, training_path = api / pair["api_path"], training / pair["training_path"]
    out = {"name": pair["name"], "api_path": api_path, "training_path": training_path, "invalidates": pair.get("invalidates", [])}
    if not api_path.is_file() or not training_path.is_file():
        return {**out, "status": MISSING, "detail": f"missing {'api' if not api_path.is_file() else 'training'} file"}
    api_bytes, training_bytes = api_path.read_bytes(), training_path.read_bytes()
    if normalised(api_bytes) != normalised(training_bytes):
        diff = list(difflib.unified_diff(normalised(api_bytes).decode("utf-8", "replace").splitlines(),
                                         normalised(training_bytes).decode("utf-8", "replace").splitlines(), lineterm="", n=0))
        only_api = sum(1 for line in diff if line.startswith("-") and not line.startswith("---"))
        only_training = sum(1 for line in diff if line.startswith("+") and not line.startswith("+++"))
        return {**out, "status": DIFFER, "detail": f"{only_api} line(s) only in api, {only_training} only in training"}
    if _sha(normalised(api_bytes)) != pair["sha256"]:
        return {**out, "status": STALE_RECORD, "detail": "the copies agree; contract_mirrors.json records another checksum"}
    if api_bytes != training_bytes:
        crlf = "api" if b"\r\n" in api_bytes else "training"
        return {**out, "status": LINE_ENDINGS, "detail": f"same content; the {crlf} working copy has Windows line endings"}
    return {**out, "status": OK, "detail": ""}


def load(api: Path) -> dict:
    return json.loads((api / MIRRORS_RELATIVE).read_text(encoding="utf-8"))


def check(api: Path, training: Path = REPO_ROOT) -> List[dict]:
    return [inspect(pair, api, training) for pair in load(api)["pairs"]]


def sync(api: Path, source: str, names: List[str], write: bool, training: Path = REPO_ROOT) -> List[dict]:
    """Make the chosen pairs (default: every pair that does not pass) match `source` ('api' or 'training'), with LF
    line endings, and record the new checksum. Returns the pairs touched; nothing is written unless `write`."""
    path = api / MIRRORS_RELATIVE
    raw = path.read_text(encoding="utf-8")
    manifest = json.loads(raw)
    known = {pair["name"] for pair in manifest["pairs"]}
    unknown = [name for name in names if name not in known]
    if unknown:
        raise SystemExit(f"No mirror pair called {', '.join(unknown)}. Known: {', '.join(sorted(known))}")
    touched = []
    for pair in manifest["pairs"]:
        state = inspect(pair, api, training)
        if (names and pair["name"] not in names) or (not names and state["status"] in PASSING):
            continue
        origin = state["api_path"] if source == "api" else state["training_path"]
        target = state["training_path"] if source == "api" else state["api_path"]
        if not origin.is_file():
            raise SystemExit(f"{pair['name']}: the {source} copy does not exist ({origin})")
        content = normalised(origin.read_bytes())
        touched.append({**state, "copied_to": target, "new_sha256": _sha(content), "old_sha256": pair["sha256"]})
        if write:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
            pair["sha256"] = _sha(content)
    if write and touched:
        newline = "\r\n" if "\r\n" in raw else "\n"
        path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + ("\n" if raw.endswith("\n") else ""),
                        encoding="utf-8", newline=newline)
    return touched


def main(args) -> int:
    api = api_root(getattr(args, "api_root", None))
    if api is None:
        print("Cannot find the API checkout (looked for core/contract_mirrors.json). Pass --api-root or set SMF_API_REPO_ROOT.")
        return 2
    if args.action == "check":
        states = check(api)
        width = max(len(state["name"]) for state in states)
        for state in states:
            if state["status"] != OK:
                print(f"  {state['name']:{width}}  {state['status']}: {state['detail']}"
                      + (f"  (retrain or re-check: {', '.join(state['invalidates'])})" if state["status"] == DIFFER else ""))
        failing = [state for state in states if state["status"] not in PASSING]
        print(f"{len(states) - len(failing)} of {len(states)} mirror pairs in sync"
              + (f"; {len(failing)} need attention. Fix with `smf mirrors sync --from api|training`." if failing else "."))
        return 1 if failing else 0
    touched = sync(api, args.source, args.pair, write=args.yes)
    if not touched:
        print("Nothing to sync: every chosen pair already passes.")
        return 0
    for state in touched:
        print(f"  {state['name']}: {state['status']} ({state['detail']})\n"
              f"      {'copied' if args.yes else 'would copy'} the {args.source} copy -> {state['copied_to']}")
    families = sorted({family for state in touched if state["status"] == DIFFER for family in state["invalidates"]})
    if families:
        print(f"\nModels trained against the old file need a retrain or a re-check: {', '.join(families)}")
    print(f"\n{len(touched)} pair(s) {'synced; checksums recorded in ' + str(api / MIRRORS_RELATIVE) if args.yes else 'would change. Add --yes to write.'}")
    return 0

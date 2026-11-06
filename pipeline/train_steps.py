#!/usr/bin/env python3
"""Run a multi-step TrainTarget's steps in order, stopping at the first failure.

pipeline/registry.py's TrainTarget.build_command() points a target that has
`steps` at this module, so the dashboard (one subprocess per job) and the CLI
both run a spatial/station family exactly like a single-script target.

Usage:
    python -m pipeline.train_steps <model_type>
    python -m pipeline.train_steps <model_type> --list       # print the steps, run nothing
    python -m pipeline.train_steps <model_type> --from-step 3  # resume after fixing a failure (1-based)
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import paths
from pipeline.registry import TRAIN_TARGETS_BY_TYPE

# Step args may hold two kinds of placeholder:
#   {env:NAME}          a value the user must supply (resolved - and checked - before ANY step runs)
#   {latest:REL_GLOB}   the newest file matching REL_GLOB under SMF_DATA_ROOT, resolved just before
#                       its step runs, so it picks up a checkpoint an earlier step just wrote
_PLACEHOLDER = re.compile(r"\{(env|latest):([^}]+)\}")


class StepInputError(Exception):
    pass


def missing_env(args: List[str]) -> List[str]:
    return sorted({name for arg in args for kind, name in _PLACEHOLDER.findall(arg)
                   if kind == "env" and not os.getenv(name, "").strip()})


def resolve_args(args: List[str]) -> List[str]:
    def substitute(match):
        kind, value = match.groups()
        if kind == "env":
            return os.environ[value].strip()
        candidates = [p for p in paths.DATA_ROOT.glob(value) if p.is_file()]
        if not candidates:
            raise StepInputError(f"no file matches {{latest:{value}}} under {paths.DATA_ROOT} - did an earlier step fail to write it?")
        chosen = max(candidates, key=lambda p: p.stat().st_mtime)
        print(f"   {{latest:{value}}} -> {chosen}", flush=True)
        return str(chosen)
    return [_PLACEHOLDER.sub(substitute, arg) for arg in args]


def run_steps(model_type: str, *, from_step: int = 1, list_only: bool = False) -> int:
    target = TRAIN_TARGETS_BY_TYPE.get(model_type)
    if target is None or not target.steps:
        print(f"{model_type!r} has no multi-step training chain registered "
              f"(known: {sorted(t.model_type for t in TRAIN_TARGETS_BY_TYPE.values() if t.steps)})")
        return 2
    missing = [step.label for step in target.steps if not step.available()]
    if missing:
        print(f"Cannot run {target.label}: missing script(s) for step(s): {', '.join(missing)}")
        return 2

    total = len(target.steps)
    print(f"=== {target.label}: {total} step(s) ===")
    for index, step in enumerate(target.steps, start=1):
        print(f"  {index}. {step.label}: {' '.join(step.build_command()[1:])}")
    if list_only:
        return 0

    needed = missing_env([arg for step in target.steps[from_step - 1:] for arg in step.args])
    if needed:
        print(f"\nCannot run {target.label}: set {', '.join(needed)} (environment or {paths.REPO_ROOT / '.env'}) first.")
        return 2

    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    for index, step in enumerate(target.steps, start=1):
        if index < from_step:
            continue
        print(f"\n=== [{index}/{total}] {step.label} ===", flush=True)
        try:
            resolved = resolve_args(step.args)
        except StepInputError as error:
            print(f"Step {index}/{total} ({step.label}) cannot start: {error}")
            return 2
        command = step.build_command(resolved)
        print(f"$ {' '.join(command)}", flush=True)
        started = time.time()
        code = subprocess.run(command, cwd=str(target.cwd), env=env).returncode
        elapsed = time.time() - started
        if code != 0:
            print(f"\nStep {index}/{total} ({step.label}) FAILED with exit {code} after {elapsed:.0f}s - "
                  f"stopping. Fix it, then resume with: python -m pipeline.train_steps {model_type} --from-step {index}")
            return code
        print(f"[{index}/{total}] {step.label}: ok ({elapsed:.0f}s)", flush=True)
    print(f"\n=== {target.label}: all steps complete ===")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model_type")
    parser.add_argument("--from-step", type=int, default=1, help="Resume at this 1-based step number")
    parser.add_argument("--list", action="store_true", dest="list_only", help="Print the steps and exit")
    args = parser.parse_args()
    return run_steps(args.model_type, from_step=args.from_step, list_only=args.list_only)


if __name__ == "__main__":
    sys.exit(main())

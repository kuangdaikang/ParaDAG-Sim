#!/usr/bin/env python3
"""Apply the ParaDAG-Sim changes to the pinned upstream backend submodules."""

import json
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "backend" / "manifest.json").read_text())
    pending = []
    for model in manifest["backends"]:
        directory = root / "backend" / model["backend"]
        if not (directory / ".git").exists():
            sys.exit(f"{model['backend']}: submodule is not initialized; "
                     "run git submodule update --init first")
        revision = subprocess.check_output(
            ["git", "-C", str(directory), "rev-parse", "HEAD"], text=True
        ).strip()
        if revision != model["source_commit"]:
            sys.exit(f"{model['backend']}: expected {model['source_commit']}, "
                     f"found {revision}; restore the pinned submodule revision first")
        patch = root / "backend" / model["patch"]
        command = ["git", "-C", str(directory), "apply", "--whitespace=nowarn"]
        reverse = subprocess.run(
            command + ["--reverse", "--check", str(patch)], capture_output=True
        )
        if reverse.returncode == 0:
            print(f"{model['backend']}: already applied")
            continue
        check = subprocess.run(
            command + ["--check", str(patch)], capture_output=True, text=True
        )
        if check.returncode:
            sys.exit(f"{model['backend']}: patch conflicts with local files; "
                     f"no pending patches were applied\n{check.stderr}")
        pending.append((model["backend"], command + [str(patch)]))

    # Preflight every backend before changing any of them.
    for name, command in pending:
        subprocess.run(command, check=True)
        print(f"{name}: applied")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Reproduce the Kettle fork from a pinned local llama.cpp source tree."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
PATCHES = HERE.parent / "patches"
SPEC = json.loads((HERE / "engine-files.json").read_text())


def verify(tree, stage):
    for name, hashes in SPEC["files"].items():
        path = tree / name
        if not path.resolve().is_relative_to(tree) or path.is_symlink():
            raise SystemExit(f"Expected a regular local file at {name}")
        got = hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None
        if got != hashes[stage]:
            raise SystemExit(f"Content mismatch at {name}. Expected {hashes[stage]}, got {got}.")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path, help="upstream checkout or extracted source")
    cli.add_argument("dest", type=Path, nargs="?", help="new output directory")
    cli.add_argument("--verify", action="store_true", help="check patched tree only")
    args = cli.parse_args()
    src = args.source.resolve(strict=True)
    if args.verify:
        if args.dest:
            cli.error("Pass just the patched source path with --verify")
        verify(src, 1)
        print(f"Verified {len(SPEC['files'])} engine files")
        return
    if not args.dest:
        cli.error("A new destination is required")
    dst = args.dest.resolve()
    if dst.exists() or dst.is_relative_to(src):
        cli.error("Choose a new output directory outside the source tree")
    if (src / ".git").exists():
        rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=src, text=True).strip()
        if rev != SPEC["pin"]:
            raise SystemExit(f"Expected llama.cpp {SPEC['pin']}, got {rev}")
        if subprocess.check_output(["git", "status", "--porcelain"], cwd=src):
            raise SystemExit("Use a clean upstream checkout")
    verify(src, 0)
    dst.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        tree = Path(tmp) / "engine"
        shutil.copytree(src, tree, symlinks=True,
                        ignore=shutil.ignore_patterns(".git", "build", "build-*", "__pycache__", ".DS_Store"))
        env = dict(os.environ, GIT_CEILING_DIRECTORIES=tmp)
        for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR"):
            env.pop(key, None)
        for patch, options in [
            (PATCHES / "usualkettle-ggml-intel-hybrid.patch", []),
            (PATCHES / "usualkettle-neutrino2-upgrades.patch", []),
            # The other dossier hunks overlap the preceding patch.
            (PATCHES / "usualkettle-dossier-improvements.patch", ["--include=ggml/src/ggml-quants.c"]),
            (HERE / "kettle-engine.patch", []),
            (HERE / "uk126" / "uk126.patch", []),
            (HERE / "ngram-simple.patch", []),
            (HERE / "kq3s-head-basis.patch", []),
            (HERE / "uk062-bp.patch", []),
            (HERE / "uk200-q3k-prefetch.patch", []),
            (HERE / "uk149-short-q4.patch", []),
        ]:
            subprocess.run(["git", "apply", "--whitespace=nowarn", *options, str(patch)],
                           cwd=tree, env=env, check=True)
        verify(tree, 1)
        tree.rename(dst)
    print(f"Wrote {dst} and verified {len(SPEC['files'])} modified files")


if __name__ == "__main__":
    main()

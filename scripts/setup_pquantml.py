#!/usr/bin/env python3
"""Build the patched PQuantML used by this project and install it (cross-platform).

third_party/pquantml.patch is one diff from the pinned upstream commit PIN of PQuantML (Apache-2.0,
https://github.com/cern-nextgen/PQuantML) to the library this project trains with: upstream's folded-BatchNorm branch
(add-batchnormdense-layers, af779bd) merged in, plus the source changes this project builds on (folded BatchNorm
layers, EBOPs of depthwise convolutions, pruning setup, distillers, BatchNorm conversion, optional float scale).

    python scripts/setup_pquantml.py                  # clone, patch, verify, pip install -e (no dependencies)
    python scripts/setup_pquantml.py --no-install     # only build and verify third_party/PQuantML
    python scripts/setup_pquantml.py --dest <dir>     # build elsewhere

The build clones upstream into --dest (default third_party/PQuantML, git-ignored), checks out PIN on the local branch
BRANCH, applies the patch and commits it inside that clone. The result is verified by its tree hash. Running the
script again on a finished build only verifies it (and installs it unless --no-install).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL = "https://github.com/cern-nextgen/PQuantML.git"
PIN = "136a347e11ff6fd6c9e291ba20028b95e6bb1881"
PATCH = ROOT / "third_party" / "pquantml.patch"
BRANCH = "pfjetlite"
TREE = "df60dc668291a82a53583fc766fda632a7814bcc"  # git tree of PIN + PATCH
# the commit inside the clone needs an identity; a fixed one keeps the build independent of the user's git config
IDENTITY = {"GIT_AUTHOR_NAME": "pfjetlite setup", "GIT_AUTHOR_EMAIL": "setup@localhost",
            "GIT_COMMITTER_NAME": "pfjetlite setup", "GIT_COMMITTER_EMAIL": "setup@localhost"}


def git(dest: Path, *args: str, env: dict | None = None) -> str:
    r = subprocess.run(["git", "-C", str(dest), *args], capture_output=True, env=env)
    if r.returncode != 0:
        raise SystemExit(f"git {' '.join(args)} failed:\n{r.stderr.decode(errors='replace')}")
    return r.stdout.decode(errors="replace").strip()


def build(dest: Path) -> None:
    print(f"cloning {URL} -> {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    # autocrlf off from the first checkout: the patch is LF, and a CRLF checkout (Windows default) would not apply
    subprocess.run(["git", "clone", "-q", "-c", "core.autocrlf=false", URL, str(dest)], check=True)
    git(dest, "checkout", "-q", "-B", BRANCH, PIN)
    git(dest, "apply", "--binary", "--whitespace=nowarn", str(PATCH))
    git(dest, "add", "-A")
    env = dict(os.environ, **IDENTITY)
    git(dest, "commit", "-q", "--no-verify", "-m", "Apply pquantml.patch: folded-BatchNorm branch (af779bd) and project changes",
        env=env)
    print(f"  {BRANCH}: {PIN[:7]} + {PATCH.name}, committed")


def verify(dest: Path) -> None:
    tree = git(dest, "rev-parse", "HEAD^{tree}")
    if tree != TREE:
        raise SystemExit(f"{dest}: HEAD has tree {tree}, expected {TREE} ({PIN[:7]} + {PATCH.name})")
    if git(dest, "status", "--porcelain", "--untracked-files=no"):
        raise SystemExit(f"{dest}: tracked files differ from HEAD")
    if git(dest, "merge-base", "--is-ancestor", PIN, "HEAD") != "":
        raise SystemExit(f"{dest}: HEAD does not descend from {PIN[:7]}")
    print(f"verified: {dest} HEAD = {PIN[:7]} + {PATCH.name} (tree {TREE[:12]})")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", type=Path, default=ROOT / "third_party" / "PQuantML")
    ap.add_argument("--no-install", action="store_true", help="build and verify only; do not pip install")
    a = ap.parse_args()
    dest = a.dest.resolve()
    if (dest / ".git").exists():
        print(f"{dest} exists: verifying")
    elif dest.exists() and any(dest.iterdir()):
        raise SystemExit(f"{dest} exists and is not a git clone; remove it or choose another --dest")
    else:
        build(dest)
    verify(dest)
    if not a.no_install:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", str(dest), "--no-deps"], check=True)
        print("installed (editable, no dependencies)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

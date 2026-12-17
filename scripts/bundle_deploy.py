#!/usr/bin/env python3
"""Make a folder of packages (scripts/compress_for_fpga.py) self-contained, and zip it.

    python scripts/bundle_deploy.py deploy          # -> deploy/code, deploy/check_packages.py, deploy.zip

Copies the code a reader needs to load the networks into <folder>/code (src/pfjetlite, the PQuantML patch and its
setup script, requirements, licences), with VERSION.txt naming the commit it was copied from and whether the working
tree had changes. Writes <folder>/check_packages.py, which loads every package's model_final.pt with that code and
compares its outputs on reference.npz's inputs. Adds the setup steps to <folder>/README.md and writes <folder>.zip
next to the folder.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = ["src/pfjetlite", "scripts/setup_pquantml.py", "scripts/compress_for_fpga.py", "scripts/final_model_example.py",
        "third_party/pquantml.patch", "requirements.txt", "pyproject.toml", "LICENSE", "LICENSE-CC-BY-4.0", "NOTICE"]
MARK = "## Setup and check"

CHECK = '''#!/usr/bin/env python3
"""Load every network in this folder with the code in ./code and check it reproduces its reference outputs.

    python check_packages.py

Needs PyTorch and the patched PQuantML (README.md, Setup and check). Exits 1 if any network differs.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "torch")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "code" / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import pfjetlite  # noqa: E402
from pfjetlite.ssd.train import load_ssd_checkpoint  # noqa: E402

print(f"pfjetlite from {Path(pfjetlite.__file__).parent}")
bad = 0
for pkg in sorted(p.parent for p in HERE.glob("*/model_final.pt")):
    model, cfg = load_ssd_checkpoint(pkg / "model_final.pt", torch.device("cpu"))
    ref = np.load(pkg / "reference.npz")
    with torch.no_grad():
        out = dict(zip(("loc", "cls", "reg"), model.eval()(torch.from_numpy(ref["x"]), with_aux=False)))
    diff = max(float(np.abs(out[k].numpy() - ref[k]).max()) for k in out)
    n_diff = sum(int((out[k].numpy() != ref[k]).sum()) for k in out)
    n_all = sum(ref[k].size for k in out)
    bad += n_diff > 0
    print(f"{pkg.name}: " + ("identical" if not n_diff else f"DIFFERS in {n_diff} of {n_all} values")
          + f" on {ref['x'].shape[0]} reference images (max |diff| {diff:.3g})")
sys.exit(1 if bad else 0)
'''

SETUP = f'''{MARK}

Everything needed is in this folder: `code/` holds the PFJet-Lite code that loads the networks (see
`code/VERSION.txt`), so the public repository is not needed. In the repository, `code/` and `check_packages.py`
are left out of git: `python scripts/bundle_deploy.py deploy` writes them and zips the folder as `deploy.zip`. Python 3.11 or 3.12, and `git` for the PQuantML build:

```bash
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
                                          # (or the cu126/cu128/cu130 index for a GPU)
pip install -r code/requirements.txt
python code/scripts/setup_pquantml.py      # clones PQuantML 136a347, applies code/third_party/pquantml.patch, installs it
python check_packages.py                   # loads each network and compares its outputs with reference.npz
```

`check_packages.py` prints `identical` for each network that loads and reproduces its reference outputs. The
references were made on a CPU, and all five networks give them exactly there, with 1 to 8 threads and batches of 1
or 16. On other hardware the float-scale network may differ in a few values: a step that is not a power of two can
put a value on a rounding edge, where the order of float operations decides. The power-of-two networks should not
differ anywhere.
'''


def git(*args: str) -> str:
    r = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else "unknown"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path, help="the --out folder of compress_for_fpga.py")
    a = ap.parse_args()
    out = a.folder.resolve()
    if not any(out.glob("*/model_final.pt")):
        raise SystemExit(f"{out}: no packages (*/model_final.pt)")
    code = out / "code"
    shutil.rmtree(code, ignore_errors=True)
    for rel in CODE:
        src, dst = ROOT / rel, code / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        else:
            shutil.copy2(src, dst)
    changed = git("status", "--porcelain", "--", "src", "scripts", "third_party", "requirements.txt", "pyproject.toml")
    (code / "VERSION.txt").write_text(
        f"PFJet-Lite commit {git('rev-parse', 'HEAD')}"
        + (" with uncommitted changes in the files copied here\n" if changed else "\n"), encoding="utf-8")
    (out / "check_packages.py").write_text(CHECK, encoding="utf-8")
    readme = out / "README.md"
    text = readme.read_text(encoding="utf-8") if readme.is_file() else "# Final compressed networks\n"
    text = text.split(MARK)[0].rstrip() + "\n\n" + SETUP
    readme.write_text(text, encoding="utf-8")
    archive = out.with_suffix(".zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(p for p in out.rglob("*") if p.is_file() and "__pycache__" not in p.parts):
            z.write(f, Path(out.name) / f.relative_to(out))
    print(f"{out}: code and check_packages.py added; {archive} ({archive.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

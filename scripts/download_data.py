#!/usr/bin/env python3
"""Download the Jet-SSD dataset (Zenodo record 4883651) with resume and MD5 verification.

    python scripts/download_data.py                 # all files into data/raw/jet_ssd/
    python scripts/download_data.py --only SSD_5.h5 # a single file (smallest is ~339 MB)
    python scripts/download_data.py --verify-only   # re-check MD5 of what is on disk

The file list and checksums come from the Zenodo API, so nothing is hard-coded except
the record id. A file is only considered done when its MD5 matches; partial files are
resumed with an HTTP Range request. A manifest with sizes and checksums is written next
to the data (data/raw/jet_ssd/MANIFEST.json) so later steps can assert they read the
exact bytes that were verified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.request
from pathlib import Path

RECORD_ID = 4883651
API = f"https://zenodo.org/api/records/{RECORD_ID}"
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "data" / "raw" / "jet_ssd"
CHUNK = 1 << 20  # 1 MiB
USER_AGENT = "pfjetlite-data-fetch/1.0"


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(CHUNK * 8), b""):
            h.update(block)
    return h.hexdigest()


def fetch_listing() -> list[dict]:
    req = urllib.request.Request(API, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as r:
        record = json.load(r)
    files = []
    for f in record["files"]:
        algo, digest = f["checksum"].split(":", 1)
        assert algo == "md5", f"unexpected checksum algo {algo}"
        files.append({"key": f["key"], "size": int(f["size"]), "md5": digest, "url": f["links"]["self"]})
    return sorted(files, key=lambda f: f["key"])


def download(entry: dict, out_dir: Path, retries: int = 5) -> None:
    dest = out_dir / entry["key"]
    part = dest.with_suffix(dest.suffix + ".part")
    if dest.exists() and dest.stat().st_size == entry["size"]:
        print(f"[skip] {entry['key']} already complete (size match); verifying md5 ...", flush=True)
        return
    for attempt in range(1, retries + 1):
        have = part.stat().st_size if part.exists() else 0
        if have > entry["size"]:
            part.unlink()
            have = 0
        headers = {"User-Agent": USER_AGENT}
        if have:
            headers["Range"] = f"bytes={have}-"
        req = urllib.request.Request(entry["url"], headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                if have and r.status != 206:  # server ignored the range: restart
                    have = 0
                    mode = "wb"
                else:
                    mode = "ab" if have else "wb"
                t0 = last = time.time()
                done = have
                with part.open(mode) as f:
                    while True:
                        buf = r.read(CHUNK)
                        if not buf:
                            break
                        f.write(buf)
                        done += len(buf)
                        if time.time() - last > 30:
                            last = time.time()
                            rate = (done - have) / max(last - t0, 1e-6) / 1e6
                            print(f"  {entry['key']}: {done/1e6:8.1f}/{entry['size']/1e6:.1f} MB  {rate:5.1f} MB/s", flush=True)
            if part.stat().st_size == entry["size"]:
                part.replace(dest)
                return
            print(f"[warn] {entry['key']}: short read ({part.stat().st_size} of {entry['size']}), retrying", flush=True)
        except Exception as e:  # network hiccup: resume from what we have
            print(f"[warn] {entry['key']}: attempt {attempt} failed: {e!r}", flush=True)
        time.sleep(min(30, 2 ** attempt))
    raise RuntimeError(f"failed to download {entry['key']} after {retries} attempts")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--only", nargs="*", help="file keys to fetch (default: all)")
    ap.add_argument("--verify-only", action="store_true")
    a = ap.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    listing = fetch_listing()
    if a.only:
        unknown = set(a.only) - {f["key"] for f in listing}
        if unknown:
            print(f"unknown keys: {sorted(unknown)}", file=sys.stderr)
            return 2
        listing = [f for f in listing if f["key"] in a.only]

    print(f"Zenodo record {RECORD_ID}: {len(listing)} files, {sum(f['size'] for f in listing)/1e9:.2f} GB -> {a.out}")
    failures = []
    for entry in listing:
        if not a.verify_only:
            download(entry, a.out)
        dest = a.out / entry["key"]
        if not dest.exists():
            failures.append(f"{entry['key']}: missing")
            continue
        got = md5sum(dest)
        ok = got == entry["md5"]
        print(f"[{'ok' if ok else 'BAD'}] {entry['key']} md5={got}", flush=True)
        if not ok:
            failures.append(f"{entry['key']}: md5 {got} != {entry['md5']}")
            dest.rename(dest.with_suffix(dest.suffix + ".bad"))

    manifest_path = a.out / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest.update({"record": RECORD_ID, "source": API})
    files = manifest.setdefault("files", {})
    for entry in listing:
        if (a.out / entry["key"]).exists():
            files[entry["key"]] = {"size": entry["size"], "md5": entry["md5"]}
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))

    if failures:
        print("FAILURES:\n  " + "\n  ".join(failures), file=sys.stderr)
        return 1
    print("all files verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())

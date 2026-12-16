"""Convert the raw Jet-SSD HDF5 files into compact CSR arrays (one directory per split).

Layout of `<out>/<split>/`:

    meta.json                       counts, channels, source files and their MD5s
    <channel>_ptr.npy   int64 (n+1)  event i owns entries [ptr[i], ptr[i+1])
    <channel>_eta.npy   int16        eta bin index, 0..339
    <channel>_phi.npy   int16        phi bin index, 0..359
    <channel>_val.npy   float32      ET (calo) or pT (tracks), GeV
    labels_ptr.npy      int64 (n+1)
    labels.npy          float32 (m, 4)  [raw_class_id, eta_idx, phi_idx, pt]  exactly as stored in the HDF5
    source.npy          int32 (n, 2)    (file index within the split, event index within that file)

Nothing is filtered or transformed here: this step is a lossless re-encoding, checked by
tests/test_data.py against the HDF5. Label cleaning and rendering live in `render.py`.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from . import geometry as G

FORMAT_VERSION = 1


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def _flatten(objs: np.ndarray, dtype) -> tuple[np.ndarray, np.ndarray]:
    lengths = np.fromiter((len(a) for a in objs), dtype=np.int64, count=len(objs))
    ptr = np.zeros(len(objs) + 1, dtype=np.int64)
    np.cumsum(lengths, out=ptr[1:])
    flat = np.concatenate([np.asarray(a, dtype=dtype) for a in objs]) if len(objs) else np.zeros(0, dtype)
    assert flat.shape[0] == ptr[-1]
    return ptr, flat


def convert_split(raw_dir: Path, out_dir: Path, split: str, check_md5: bool = True) -> dict:
    files = G.SPLIT_FILES[split]
    out = out_dir / split
    out.mkdir(parents=True, exist_ok=True)

    per_channel: dict[str, dict[str, list[np.ndarray]]] = {c: {"len": [], "eta": [], "phi": [], "val": []} for c in G.CHANNELS_ALL}
    label_lens, label_rows, source = [], [], []
    sources_meta = []
    for fi, fname in enumerate(files):
        path = raw_dir / fname
        sources_meta.append({"file": fname, "size": path.stat().st_size, "md5": _md5(path) if check_md5 else None})
        with h5py.File(path, "r") as f:
            n = len(f["labels"])
            for ch in G.CHANNELS_ALL:
                vfield = f"{ch}_{G.CHANNEL_VALUE_FIELD[ch]}"
                eta, phi, val = f[f"{ch}_Eta"][:], f[f"{ch}_Phi"][:], f[vfield][:]
                assert len(eta) == len(phi) == len(val) == n, (fname, ch)
                for name, arr, dt in (("eta", eta, np.int16), ("phi", phi, np.int16), ("val", val, np.float32)):
                    ptr, flat = _flatten(arr, dt)
                    per_channel[ch][name].append(flat)
                    if name == "eta":
                        per_channel[ch]["len"].append(np.diff(ptr))
                    else:
                        assert np.array_equal(np.diff(ptr), per_channel[ch]["len"][-1]), (fname, ch, name)
            labels = f["labels"][:]
            lens = np.fromiter((len(a) for a in labels), dtype=np.int64, count=n)
            assert np.all(lens % 4 == 0), f"{fname}: label rows not multiples of 4"
            label_lens.append(lens // 4)
            label_rows.append(np.concatenate([np.asarray(a, np.float32).reshape(-1, 4) for a in labels]))
            source.append(np.stack([np.full(n, fi, np.int32), np.arange(n, dtype=np.int32)], axis=1))

    n_total = int(sum(len(s) for s in source))
    meta = {
        "format_version": FORMAT_VERSION,
        "split": split,
        "n_events": n_total,
        "channels": list(G.CHANNELS_ALL),
        "sources": sources_meta,
        "entries": {},
    }
    for ch in G.CHANNELS_ALL:
        lens = np.concatenate(per_channel[ch]["len"])
        ptr = np.zeros(n_total + 1, np.int64)
        np.cumsum(lens, out=ptr[1:])
        eta = np.concatenate(per_channel[ch]["eta"])
        phi = np.concatenate(per_channel[ch]["phi"])
        val = np.concatenate(per_channel[ch]["val"])
        assert eta.min() >= 0 and eta.max() < G.N_ETA, (ch, eta.min(), eta.max())
        assert phi.min() >= 0 and phi.max() < G.N_PHI, (ch, phi.min(), phi.max())
        assert np.isfinite(val).all(), ch
        np.save(out / f"{ch}_ptr.npy", ptr)
        np.save(out / f"{ch}_eta.npy", eta)
        np.save(out / f"{ch}_phi.npy", phi)
        np.save(out / f"{ch}_val.npy", val)
        meta["entries"][ch] = int(ptr[-1])
    lens = np.concatenate(label_lens)
    lptr = np.zeros(n_total + 1, np.int64)
    np.cumsum(lens, out=lptr[1:])
    rows = np.concatenate(label_rows)
    assert rows.shape == (lptr[-1], 4)
    np.save(out / "labels_ptr.npy", lptr)
    np.save(out / "labels.npy", rows)
    np.save(out / "source.npy", np.concatenate(source))
    meta["entries"]["labels"] = int(lptr[-1])
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta

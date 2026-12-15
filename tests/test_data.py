"""Tests against the real dataset (marker `data`)."""
import h5py
import numpy as np
import pytest

from pfjetlite.data import geometry as G
from pfjetlite.data.store import EventStore

pytestmark = pytest.mark.data


@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_split_sizes_and_sources(processed_dir, split):
    s = EventStore(processed_dir, split, channels=G.CHANNELS_ALL)
    assert len(s) == G.SPLIT_SIZES[split]
    assert [x["file"] for x in s.meta["sources"]] == list(G.SPLIT_FILES[split])


@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_conversion_is_lossless(processed_dir, raw_dir, split):
    """Random events (and the first/last of each file) must equal the HDF5 bit for bit."""
    s = EventStore(processed_dir, split, channels=G.CHANNELS_ALL)
    rng = np.random.default_rng(0)
    idx = set(rng.choice(len(s), 40, replace=False).tolist()) | {0, len(s) - 1}
    handles = {f: h5py.File(raw_dir / f, "r") for f in G.SPLIT_FILES[split]}
    try:
        for i in sorted(idx):
            fi, ei = s.source(i)
            f = handles[G.SPLIT_FILES[split][fi]]
            ev = s.event(i)
            for ch in G.CHANNELS_ALL:
                e, p, v = ev.channels[ch]
                np.testing.assert_array_equal(e, f[f"{ch}_Eta"][ei])
                np.testing.assert_array_equal(p, f[f"{ch}_Phi"][ei])
                np.testing.assert_array_equal(v, f[f"{ch}_{G.CHANNEL_VALUE_FIELD[ch]}"][ei])
            np.testing.assert_array_equal(ev.labels, f["labels"][ei].reshape(-1, 4))
    finally:
        for h in handles.values():
            h.close()


def _id_sets(store):
    lp = np.load(store.dir / "labels_ptr.npy")
    lab = np.load(store.dir / "labels.npy")
    ids = lab[:, 0].astype(np.int64)
    ev = np.repeat(np.arange(len(lp) - 1), np.diff(lp))
    has = np.zeros((len(lp) - 1, 3), bool)
    has[ev, ids] = True
    return has


@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_processes_are_disjoint(processed_dir, split):
    """The label-cleaning rule assumes the three processes never mix: no event has H together with t or V."""
    has = _id_sets(EventStore(processed_dir, split))
    t, v, h = has[:, 0], has[:, 1], has[:, 2]
    assert not (h & (t | v)).any()
    frac = np.array([t.mean(), (v & ~t).mean(), h.mean()])
    np.testing.assert_allclose(frac, 1 / 3, atol=0.01)  # balanced tt / VV / HH mix


def test_top_daughter_w_lie_inside_top_jets(processed_dir):
    """Evidence behind dropping V in top events: most W labels sit within dR < 0.8 of a top."""
    s = EventStore(processed_dir, "val")
    rng = np.random.default_rng(1)
    drs = []
    for i in rng.choice(len(s), 3000, replace=False):
        lab = s.event(int(i)).labels
        t, v = lab[lab[:, 0] == G.RAW_T], lab[lab[:, 0] == G.RAW_V]
        if len(t) == 0:
            continue
        for w in v:
            de = (w[1] - t[:, 1]) * G.D_ETA
            dp = np.abs(w[2] - t[:, 2])
            dp = np.minimum(dp, G.N_PHI - dp) * G.D_PHI
            drs.append(np.hypot(de, dp).min())
    drs = np.array(drs)
    assert len(drs) > 500
    assert np.median(drs) < 0.2 and (drs < 0.8).mean() > 0.9

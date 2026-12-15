"""The Zenodo duplication finding and the split schemes built on it (marker `data`)."""
import hashlib

import numpy as np
import pytest

from pfjetlite.data import geometry as G
from pfjetlite.data.splits import process_tags, split_parts
from pfjetlite.data.store import EventStore
from pfjetlite.ssd.data import make_ssd_dataset

pytestmark = pytest.mark.data


def _fp(ev):
    h = hashlib.blake2b(digest_size=16)
    for e, p, v in ev.channels.values():
        h.update(e.tobytes() + p.tobytes() + v.tobytes())
    h.update(ev.labels.tobytes())
    return h.digest()


@pytest.mark.parametrize("split,n_unique", [("train", 30_000), ("val", 12_000)])
def test_zenodo_train_and_val_files_are_triplicates(processed_dir, split, n_unique):
    """File k of a split holds the same events, in the same order, as file 0."""
    s = EventStore(processed_dir, split, channels=G.CHANNELS_ALL)
    src = np.load(s.dir / "source.npy")
    assert np.bincount(src[:, 0]).tolist() == [n_unique] * 3
    for i in np.random.default_rng(0).choice(n_unique, 25, replace=False):
        a = _fp(s.event(int(i)))
        assert a == _fp(s.event(int(i) + n_unique)) == _fp(s.event(int(i) + 2 * n_unique))


def test_test_file_events_are_not_repeated(processed_dir):
    s = EventStore(processed_dir, "test")
    idx = np.random.default_rng(1).choice(len(s), 3000, replace=False)
    fps = [_fp(s.event(int(i))) for i in idx]
    assert len(set(fps)) == len(fps)


@pytest.mark.parametrize("scheme,sizes", [("dedup", (30_000, 12_000, 90_000)), ("resplit", (90_000, 12_000, 30_000))])
def test_scheme_sizes_and_disjointness(processed_dir, scheme, sizes):
    parts = {s: split_parts(processed_dir, scheme, s) for s in ("train", "val", "test")}
    got = tuple(sum(len(i) for _, i in parts[s]) for s in ("train", "val", "test"))
    assert got == sizes
    keys = {s: {(st.split, int(i)) for st, idx in parts[s] for i in idx} for s in parts}
    assert not keys["train"] & keys["test"] and not keys["train"] & keys["val"] and not keys["val"] & keys["test"]
    for s in parts:
        for st, idx in parts[s]:
            assert len(np.unique(idx)) == len(idx)
            if st.split in ("train", "val"):
                assert (np.load(st.dir / "source.npy")[idx, 0] == 0).all()  # only the first copy is ever used


def test_resplit_is_stratified_and_deterministic(processed_dir):
    a = split_parts(processed_dir, "resplit", "train")[1][1]
    b = split_parts(processed_dir, "resplit", "train")[1][1]
    np.testing.assert_array_equal(a, b)
    assert hashlib.sha256(a.astype(np.int64).tobytes()).hexdigest()[:16] == RESPLIT_TRAIN_SHA
    tags = process_tags(EventStore(processed_dir, "test"))
    te = split_parts(processed_dir, "resplit", "test")[0][1]
    for t in (0, 1, 2):
        assert abs((tags[a] == t).mean() - (tags[te] == t).mean()) < 0.002


def test_dataset_limit_is_random_not_head(processed_dir):
    ds = make_ssd_dataset(processed_dir, "dedup", "train", G.DEFAULT_CHANNELS, limit=300, seed=0)
    assert abs(len(ds) - 300) <= 1
    idx = ds.datasets[0].indices
    assert idx.max() > 20_000  # not the HH block at the start of the file
    tags = process_tags(ds.datasets[0].store)[idx]
    assert (np.bincount(tags, minlength=3)[:3] > 60).all()


# sha256 prefix of the resplit's SSD_6 training indices; changing the seed or the rule must be deliberate
RESPLIT_TRAIN_SHA = "e991bf734d94a6fa"

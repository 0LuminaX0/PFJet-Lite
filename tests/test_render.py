"""Rendering and label conventions on synthetic events (no dataset needed)."""
import numpy as np
import pytest

from pfjetlite.data import geometry as G
from pfjetlite.data.render import SparseEvent, eta_flip, kept_label_rows, phi_flip, render_core

CH = G.DEFAULT_CHANNELS


def random_event(rng, n=800, labels=None) -> SparseEvent:
    chans = {}
    for name in G.CHANNELS_ALL:
        flat = rng.choice(G.N_ETA * G.N_PHI, size=n, replace=False)
        chans[name] = (
            (flat // G.N_PHI).astype(np.int16),
            (flat % G.N_PHI).astype(np.int16),
            rng.exponential(5.0, size=n).astype(np.float32),
        )
    if labels is None:
        labels = [[G.RAW_H, 100, 50, 900.0], [G.RAW_H, 240, 230, 800.0]]
    return SparseEvent(chans, np.asarray(labels, np.float32).reshape(-1, 4))


# ---- inputs ---------------------------------------------------------------------------------------------------------
def test_render_core_places_and_sums(rng):
    e = np.array([5, 5, 339], np.int16)
    p = np.array([7, 7, 0], np.int16)
    v = np.array([1.0, 2.5, 4.0], np.float32)
    ev = SparseEvent({c: (e, p, v) for c in G.CHANNELS_ALL}, np.zeros((0, 4), np.float32))
    core = render_core(ev, CH)
    assert core.shape == (2, G.N_ETA, G.N_PHI)
    assert core[0, 5, 7] == pytest.approx(3.5)  # duplicates add, like energy
    assert core[1, 339, 0] == pytest.approx(4.0)
    assert core.sum() == pytest.approx(2 * 7.5)


# ---- labels ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "raw, expected",
    [
        ([G.RAW_T, G.RAW_T, G.RAW_V, G.RAW_V], [G.RAW_T, G.RAW_T]),  # W daughters of tops dropped
        ([G.RAW_T, G.RAW_V], [G.RAW_T]),
        ([G.RAW_V, G.RAW_V], [G.RAW_V, G.RAW_V]),
        ([G.RAW_H, G.RAW_H], [G.RAW_H, G.RAW_H]),
        ([G.RAW_V], [G.RAW_V]),
        ([], []),
    ],
)
def test_kept_label_rows(raw, expected):
    labels = np.array([[r, 10 * k, 20 * k, 500.0] for k, r in enumerate(raw)], np.float32).reshape(-1, 4)
    out = kept_label_rows(labels)
    assert out[:, 0].astype(int).tolist() == expected
    if expected:  # positions and pT are carried through untouched
        kept = labels[np.array(raw) != G.RAW_V] if G.RAW_T in raw else labels
        np.testing.assert_array_equal(out[:, 1:], kept[:, 1:])


def test_kept_label_rows_rejects_unknown_ids():
    with pytest.raises(AssertionError):
        kept_label_rows(np.array([[7, 1, 1, 1.0]], np.float32))


# ---- augmentation equivariance --------------------------------------------------------------------------------------
def test_eta_flip_mirrors_the_core_and_the_labels(rng):
    ev = random_event(rng, labels=[[G.RAW_V, 30, 10, 900.0], [G.RAW_V, 300, 190, 900.0]])
    np.testing.assert_array_equal(render_core(eta_flip(ev), CH), render_core(ev, CH)[:, ::-1])
    np.testing.assert_array_equal(eta_flip(ev).labels[:, 1], [309, 39])
    np.testing.assert_array_equal(eta_flip(eta_flip(ev)).labels, ev.labels)


def test_phi_flip_mirrors_the_core_and_the_labels(rng):
    ev = random_event(rng, labels=[[G.RAW_V, 30, 10, 900.0], [G.RAW_V, 300, 190, 900.0]])
    np.testing.assert_array_equal(render_core(phi_flip(ev), CH), render_core(ev, CH)[:, :, ::-1])
    np.testing.assert_array_equal(phi_flip(ev).labels[:, 2], [349, 169])
    np.testing.assert_array_equal(phi_flip(phi_flip(ev)).labels, ev.labels)


def test_augmentation_does_not_mutate_input(rng):
    ev = random_event(rng)
    before = {k: tuple(a.copy() for a in v) for k, v in ev.channels.items()}, ev.labels.copy()
    eta_flip(ev)
    phi_flip(ev)
    for k, v in ev.channels.items():
        for a, b in zip(v, before[0][k]):
            np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(ev.labels, before[1])

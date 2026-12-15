"""The switchable evaluator (pfjetlite.ssd.audit): both ends equal the reference evaluators, and each
switch changes what it says on a hand-made case."""
from __future__ import annotations

import numpy as np
import pytest

from pfjetlite.ssd.ap import PFJetAP, StandardAP
from pfjetlite.ssd.audit import STANDARD, THEIRS, APVariant, all_variants, variant_name, variants

NAMES = ("bg", "top", "V", "H")


def random_events(seed, n=300):
    """Jets of one class per event (as in the data), detections near them with noise, duplicates, wrong classes,
    false positives, misses and tied scores."""
    rng = np.random.default_rng(seed)
    for _ in range(n):
        c = rng.integers(1, 4)
        m = rng.integers(1, 5)
        jets = np.c_[np.full(m, c), rng.random(m), rng.random(m), rng.random(m)]
        if rng.random() < 0.3 and m > 1:  # two jets close together: one detection can take both (their matching)
            jets[1, 1:3] = jets[0, 1:3] + 0.02
        dets = []
        for jc, u, v, _ in jets:
            for _k in range(rng.integers(0, 3)):  # 0 = missed, 2 = duplicate
                cls = jc if rng.random() < 0.85 else rng.integers(1, 4)
                dets.append((cls, u + rng.normal(0, 0.05), (v + rng.normal(0, 0.05)) % 1, rng.random(), 0.0))
        for _k in range(rng.integers(0, 3)):  # false positives
            dets.append((rng.integers(1, 4), rng.random(), rng.random(), rng.random() * 0.5, 0.0))
        d = np.array(dets, np.float64).reshape(-1, 5)
        if len(d) > 1 and rng.random() < 0.2:
            d[1, 3] = d[0, 3]  # a tie
        d[:, 3] = np.round(d[:, 3], 2)  # more ties
        yield d, jets


@pytest.mark.parametrize("seed", range(5))
def test_the_two_ends_equal_the_reference_evaluators(seed):
    events = list(random_events(seed))
    refs = {THEIRS: PFJetAP(NAMES), STANDARD: StandardAP(NAMES)}
    ours = {v: APVariant(NAMES, *v) for v in refs}
    for d, j in events:
        for a in (*refs.values(), *ours.values()):
            a.update(d, j)
    for v, ref in refs.items():
        want, got = ref.compute(), ours[v].compute()
        for k in ("ap_top", "ap_V", "ap_H", "map"):
            assert got[k] == pytest.approx(want[k], abs=1e-12), (v, k)


def test_all_variants_are_the_twelve_combinations():
    out = all_variants(NAMES, random_events(0, n=50))
    assert len(out) == 12 == len(variants())
    assert variant_name(THEIRS) in out and variant_name(STANDARD) in out


def one(v, events):
    a = APVariant(NAMES, *v)
    for d, j in events:
        a.update(np.array(d, float).reshape(-1, 5), np.array(j, float).reshape(-1, 4))
    return a.compute()["ap_top"]


def test_their_matching_lets_one_detection_count_for_two_jets():
    jets = [(1, 0.50, 0.50, 1.0), (1, 0.52, 0.50, 1.0)]  # two top jets 0.02 apart
    dets = [(1, 0.51, 0.50, 0.9, 0.0)]  # one detection between them
    events = [(dets, jets)]
    assert one(("pfjet", "recall", "area"), events) == pytest.approx(0.5)  # one true row, two jets
    assert one(("once", "recall", "area"), events) == pytest.approx(0.5)
    # with missed jets as score-0 positives, their matching finds both jets with one detection: recall 1, AP 1
    assert one(("pfjet", "score0", "area"), events) == pytest.approx(1.0)
    assert one(("once", "score0", "area"), events) == pytest.approx(1.0)  # (1 hit + 1 score-0 row) / 2 = 1 again


def test_missed_jets_as_score0_positives_hide_the_misses():
    jets = [(1, 0.2, 0.2, 1.0), (1, 0.8, 0.8, 1.0)]
    dets = [(1, 0.2, 0.2, 0.9, 0.0)]  # the second jet is missed
    events = [(dets, jets)]
    assert one(("once", "recall", "area"), events) == pytest.approx(0.5)
    assert one(("once", "score0", "area"), events) == pytest.approx(1.0)  # the miss enters as a true positive


def test_their_summary_caps_a_perfect_detector_at_ten_elevenths():
    events = [([(1, 0.2, 0.2, 0.9 - i / 100, 0.0)], [(1, 0.2, 0.2, 1.0)]) for i in range(20)]
    assert one(("once", "recall", "pfjet11"), events) == pytest.approx(10 / 11)
    assert one(("once", "recall", "voc11"), events) == pytest.approx(1.0)
    assert one(("once", "recall", "area"), events) == pytest.approx(1.0)


def test_their_summary_gives_a_perfect_detector_with_tied_scores_one_eleventh():
    """Their curve has one point per distinct score, and a level without a point within 0.01 below it counts 0:
    with every score equal, only the recall-0 level is left."""
    events = [([(1, 0.2, 0.2, 0.9, 0.0)], [(1, 0.2, 0.2, 1.0)]) for _ in range(20)]
    assert one(THEIRS, events) == pytest.approx(1 / 11)
    assert one(STANDARD, events) == pytest.approx(1.0)


def test_no_correct_detection_is_zero_and_no_jets_is_nan():
    a = APVariant(NAMES, *STANDARD)
    a.update(np.array([[2, 0.5, 0.5, 0.9, 0.0]]), np.array([[1, 0.1, 0.1, 1.0]]))
    out = a.compute()
    assert out["ap_top"] == 0.0 and np.isnan(out["ap_H"])

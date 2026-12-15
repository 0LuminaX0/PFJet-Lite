import math

import numpy as np
import pytest

from pfjetlite.data import geometry as G


def test_eta_grid_matches_delphes_card():
    # 340 uniform bins of 0.0174 starting at -2.958 end at +2.958 (symmetric, inside (-3, 3))
    assert math.isclose(G.ETA_MIN + G.N_ETA * G.D_ETA, -G.ETA_MIN, abs_tol=1e-9)
    assert -3 < G.ETA_MIN and G.ETA_MIN + G.N_ETA * G.D_ETA < 3
    # barrel edge -85 * 0.0174 and endcap edges -2.958 + i * 0.0174 lie on the same lattice
    k = (-85 * 0.0174 - G.ETA_MIN) / G.D_ETA
    assert math.isclose(k, round(k), abs_tol=1e-9)


def test_phi_grid_covers_two_pi():
    assert math.isclose(G.N_PHI * G.D_PHI, 2 * math.pi)
    assert math.isclose(G.phi_center(0), -math.pi + G.D_PHI / 2)


def test_ak8_radius_is_about_46_pixels():
    re, rp = G.radius_in_pixels(0.8)
    assert 45.5 < re < 46.5 and 45.5 < rp < 46.5


def test_bin_centres_vectorised():
    k = np.arange(G.N_ETA)
    c = G.eta_center(k)
    assert np.allclose(np.diff(c), G.D_ETA)
    assert math.isclose(c[0] + c[-1], 0.0, abs_tol=1e-9)  # symmetric grid


def test_class_mapping():
    assert G.class_names() == G.class_names("top_v_h") == ("bg", "top", "V", "H")
    assert G.CLASS_SCHEMES["top_v_h"][1] == {G.RAW_T: 1, G.RAW_V: 2, G.RAW_H: 3}
    with pytest.raises(ValueError):
        G.class_names("top_w_z_h")
    assert sum(G.SPLIT_SIZES.values()) == 216_000

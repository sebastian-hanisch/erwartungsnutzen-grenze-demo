"""Zufallsstrom: SplitMix64 gegen den bekannten Referenzvektor, vektorisierte Folgen gleich der Klasse, Normalzahlen im Band."""

import numpy as np

import egr_rng as R
import egr_rngvec as V


def test_splitmix64_referenzvektor_seed_null():
    """Die ersten drei Ausgaben von SplitMix64 mit Zufalls-Seed 0 (Referenzimplementierung von Vigna): 0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4, 0x06C45D188009454F."""
    g = R.SplitMix64(0)
    assert [g.next_u64() for _ in range(3)] == [0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4, 0x06C45D188009454F]


def test_u64_array_und_uniform_array_gleich_der_klasse():
    for seed in (0, 1, 160102, 999999):
        g = R.SplitMix64(seed)
        erwartet = [g.next_u64() for _ in range(50)]
        assert [int(v) for v in R.u64_array(seed, 50)] == erwartet
        h = R.SplitMix64(seed)
        assert list(V.uniform_array(seed, 50)) == [h.random() for _ in range(50)]


def test_uniform_array_liegt_in_null_bis_eins_und_ist_gleichverteilt_im_band():
    u = V.uniform_array(3, 200_000)
    assert u.min() >= 0.0 and u.max() < 1.0
    assert abs(u.mean() - 0.5) < 0.005 and abs(u.var() - 1 / 12) < 0.002


def test_log_und_trig_aus_grundrechenarten_stimmen_mit_numpy_auf_1e_14():
    x = np.linspace(1e-9, 1.0, 1001)
    assert np.max(np.abs(V.log_arith(x) - np.log(x)) / np.maximum(1.0, np.abs(np.log(x)))) < 1e-14
    u = np.linspace(0, 0.999999, 1001)
    c, s = V.cos_sin_2pi(u)
    assert np.max(np.abs(c - np.cos(2 * np.pi * u))) < 1e-13 and np.max(np.abs(s - np.sin(2 * np.pi * u))) < 1e-13


def test_normalzahlen_mittel_streuung_und_form_im_band():
    z = V.normal_array(9, 400_000)
    assert abs(z.mean()) < 0.01 and abs(z.std() - 1) < 0.01
    assert abs(np.mean(np.abs(z) < 1.96) - 0.95) < 0.003
    assert V.normal_array(9, 7).shape == (7,) and V.normal_matrix(9, 3, 4).shape == (3, 4)
    assert (V.normal_array(9, 100) == V.normal_array(9, 100)).all()

"""Handbeispiele des Paares mit gemeinsamer Konsequenz (Brüche, von Hand gerechnet) und Randfälle (DEMO-PLAYBOOK §1b)."""

from fractions import Fraction as Fr

import numpy as np
import pytest

import egr_allais as X


def _ew(lot):
    return sum(p * v for v, p in lot)


def test_erwartungswerte_der_kapazitaetsvariante_von_hand(kap):
    x, a, b, c = kap
    A, B, C, D = X.lotterien(x, a, b, c)
    # A: 0,33 * 200 + 0,66 * 190 + 0,01 * (−100) = 66 + 125,4 − 1 = 190,4; C: 66 − 67 = −1; D: 64,6 − 66 = −1,4
    assert [_ew(L) for L in (A, B, C, D)] == [Fr(952, 5), 190, -1, Fr(-7, 5)]
    assert X.muster_aus_u(x, a, b, c, lambda v: Fr(v)) == "AC"        # risikoneutral: (A, C)


def test_erwartungswerte_der_kt_betraege_von_hand(kt):
    x, a, b, c = kt
    assert [_ew(L) for L in X.lotterien(x, a, b, c)] == [2409, 2400, 825, 816]


def test_zeilen_und_summe_in_bruechen(kap):
    _, a, b, c = kap
    zb, zc = X.zeilen(a, b, c)
    assert zb == (Fr(-1, 100), Fr(17, 50), Fr(-33, 100))
    assert zc == (Fr(1, 100), Fr(-17, 50), Fr(33, 100))
    assert X.zeilensumme(zb, zc) == (0, 0, 0)
    assert sum(zb) == 0 and sum(zc) == 0                     # Koeffizientensumme 0: u → αu + β ändert keine Wahl


def test_schwelle_und_tabelle_t_zu_muster(kap):
    x, a, b, c = kap
    assert X.t_schwelle(a, b) == Fr(33, 34)

    def muster(t):
        u = {-100: Fr(0), 190: t, 200: Fr(1)}
        return X.muster_aus_u(x, a, b, c, lambda v: u[v])

    erwartet = {Fr(24, 25): "AC", Fr(29, 30): "AC", Fr(97, 100): "AC", Fr(33, 34): "==", Fr(971, 1000): "BD", Fr(49, 50): "BD", Fr(99, 100): "BD"}
    for t, m in erwartet.items():
        assert muster(t) == m, t
    # in 1001 Rasterwerten t = k/1000 kommt (B, C) nie vor und (A, D) nie
    assert all(muster(Fr(k, 1000)) in ("AC", "BD") for k in range(1001))


def test_gleichstand_bei_der_schwelle_wird_nicht_als_muster_gezaehlt(kap):
    x, a, b, c = kap
    zb, zc = X.zeilen(a, b, c)
    d1, d2 = X.diffs_aus_t(zb, zc, np.array([33 / 34]))
    z = X.klassiere(d1, d2)
    assert z["Gleichstand"] == 1 and z["BC"] == z["AD"] == z["BD"] == z["AC"] == 0


def test_strukturbruch_von_hand(kap):
    x, a, b, c = kap
    f = X.fenster(a, b, c, Fr(335, 1000))
    assert f == (Fr(33, 34), Fr(66, 67), Fr(33, 2278))
    assert X.fenster(a, b, c, Fr(33, 100))[2] == Fr(1, 34)
    assert X.fenster(a, b, c, Fr(34, 100))[2] == 0            # exakte Struktur: kein Fenster
    assert X.fenster(a, b, c, Fr(35, 100))[2] == 0            # q > 1 − c: leer
    # Beispiel u = (0, 49/50, 1): bei q = 33 % erklärt es (B, C), bei q = 34 % wird es (B, D)
    u = {-100: Fr(0), 190: Fr(49, 50), 200: Fr(1)}
    A, B, C, D33 = X.lotterien(x, a, b, c, Fr(33, 100))
    assert X.eu(A, u.__getitem__) == Fr(9768, 10000) and X.eu(B, u.__getitem__) == Fr(49, 50)
    assert X.eu(C, u.__getitem__) == Fr(33, 100) and X.eu(D33, u.__getitem__) == Fr(3234, 10000)
    assert X.muster_aus_u(x, a, b, c, u.__getitem__, Fr(33, 100)) == "BC"
    assert X.eu(X.lotterien(x, a, b, c, Fr(34, 100))[3], u.__getitem__) == Fr(3332, 10000)
    assert X.muster_aus_u(x, a, b, c, u.__getitem__, Fr(34, 100)) == "BD"


def test_common_ratio_zeilen_haben_den_faktor_ein_viertel():
    z3 = (Fr(0), Fr(1), Fr(-4, 5))                # 3000 sicher gegen (4000; 0,8), in (u0, u3000, u4000)
    z4 = (Fr(0), Fr(-1, 4), Fr(1, 5))             # (4000; 0,2) gegen (3000; 0,25)
    assert all(Fr(1, 4) * p + q == 0 for p, q in zip(z3, z4))


def test_cara_wechselpunkt_stimmt_mit_der_gleichung(kap):
    x, a, b, _ = kap
    rho = X.rho_a(x, a, b)
    assert 1100 < rho < 1300
    assert abs(float(X.t_cara(x, rho)) - 33 / 34) < 1e-12
    assert abs(float(X.t_cara(x, 1e7)) - 29 / 30) < 1e-5     # Grenze ρ → ∞ ist das lineare t
    # darüber (A, C), darunter (B, D)
    zb, zc = X.zeilen(*kap[1:])
    for rho_test, erwartet in ((0.9 * rho, "BD"), (1.1 * rho, "AC")):
        d1, d2 = X.diffs_aus_t(zb, zc, X.t_cara(x, rho_test))
        assert X.klassiere(np.array([d1]), np.array([d2]))[erwartet] == 1


def test_randfall_a_oder_b_null_und_gleiche_betraege():
    # b = 0: B > A heißt a * t − a > 0, nie bei t <= 1; A und B sind dann nahe Verwandte, die Schwelle ist 1
    a, b, c = X.struktur(33, 0)
    assert X.t_schwelle(a, b) == 1
    assert X.fenster(a, b, c)[2] == 0
    # a = 0 und b = 0: A = B, es gibt nichts zu wählen
    a, b, c = X.struktur(0, 0)
    assert X.t_schwelle(a, b) is None and X.fenster(a, b, c)[2] == 0
    # x1 = x2: u(x1) steht fest (t = 1); (B, C) bleibt unmöglich
    x = (0, 100, 100)
    a, b, c = X.struktur(33, 1)
    # Von Hand: A = (100: 0,99; 0: 0,01) hat EU 0,99 < 1 = EU(B); C = (100: 0,33) hat EU 0,33 < 0,34 = EU(D): Muster (B, D)
    assert X.muster_aus_u(x, a, b, c, lambda v: Fr(v, 100)) == "BD"
    # ungültige Struktur
    with pytest.raises(ValueError):
        X.struktur(70, 40)


def test_potenzfamilie_logarithmus_bei_gamma_eins(kap):
    x, *_ = kap
    t1 = float(X.t_potenz(x, 1.0, 150.0))
    nahe = float(X.t_potenz(x, 1.0 + 1e-7, 150.0))
    assert abs(t1 - nahe) < 1e-5 and 0 < t1 < 1
    with pytest.raises(ValueError):
        X.t_potenz(x, 2.0, 50.0)                              # w0 + x0 = −50 <= 0


def test_zufallsvektoren_sind_reproduzierbar_und_ohne_bc(kap):
    _, a, b, c = kap
    n1, u1 = X.zufallsvektoren(7, 20000, a, b, c)
    n2, u2 = X.zufallsvektoren(7, 20000, a, b, c)
    assert n1 == n2 and u1 == u2
    assert n1["BC"] == n1["AD"] == u1["BC"] == u1["AD"] == 0
    assert sum(n1.values()) == 20000 == sum(u1.values())

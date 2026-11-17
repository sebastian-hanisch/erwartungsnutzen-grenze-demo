"""Eigenschaftstests (ORACLE-PLAYBOOK §5.2): Aussagen, die ohne Kenntnis des richtigen Ergebnisses gelten müssen. Je Eigenschaft 20 bis 200 Zufallsinstanzen aus dem SplitMix64-Strom, feste Zufalls-Seeds."""

import math
from fractions import Fraction as Fr

import numpy as np
import pytest

import egr_allais as X
import egr_ambiguity as AM
import egr_noise as N
import egr_rdu as R
import egr_rngvec as V


def _zufall(seed, n):
    return V.uniform_array(seed, n)


def test_positive_affine_transformation_von_u_aendert_kein_muster():
    u = _zufall(1, 5 * 50)
    x = X.KAPAZITAET
    a, b, c = X.struktur(33, 1)
    for i in range(50):
        v = sorted(Fr(int(w * 1000), 1000) for w in u[5 * i:5 * i + 3])           # monotone Nutzenwerte
        alpha, beta = Fr(1 + int(u[5 * i + 3] * 9)), Fr(int(u[5 * i + 4] * 50)) - 25
        m1 = X.muster_aus_u(x, a, b, c, dict(zip(x, v)).__getitem__)
        w = [alpha * t + beta for t in v]
        assert X.muster_aus_u(x, a, b, c, dict(zip(x, w)).__getitem__) == m1


def test_skalieren_und_verschieben_der_betraege_aendert_die_zeilen_und_t_nicht():
    u = _zufall(2, 60)
    a, b, c = X.struktur(33, 1)
    zb, zc = X.zeilen(a, b, c)
    for i in range(20):
        alpha, beta = 0.5 + 3 * u[3 * i], -200 + 400 * u[3 * i + 1]
        rho = 50 + 5000 * u[3 * i + 2]
        x = X.KAPAZITAET
        x2 = tuple(alpha * v + beta for v in x)
        assert X.zeilen(a, b, c) == (zb, zc)                                      # die Zeilen hängen nur an (a, b, c)
        assert float(X.t_cara(x2, alpha * rho)) == pytest.approx(float(X.t_cara(x, rho)), rel=1e-12)


def test_zeilensumme_null_fuer_jede_zufallsstruktur():
    u = _zufall(3, 600)
    gepruft = 0
    for i in range(300):
        nenner = (10, 20, 100, 1000)[int(u[2 * i] * 4)]
        ka = 1 + int(u[2 * i + 1] * (nenner - 2))
        kb = 1 + int(u[(2 * i + 7) % 600] * (nenner - ka)) if nenner - ka >= 2 else 0
        if kb < 1 or ka + kb >= nenner:
            continue
        a, b = Fr(ka, nenner), Fr(kb, nenner)
        zb, zc = X.zeilen(a, b, 1 - a - b)
        assert X.zeilensumme(zb, zc) == (0, 0, 0) and sum(zb) == 0
        gepruft += 1
    assert gepruft >= 100


def test_fenster_wird_mit_sinkendem_q_nicht_kleiner():
    a, b, c = X.struktur(33, 1)
    qs = [Fr(k, 1000) for k in range(400, 279, -5)]                               # q fällt von 40 % auf 28 %
    laengen = [X.fenster(a, b, c, q)[2] for q in qs]
    assert all(x <= y for x, y in zip(laengen, laengen[1:]))
    assert laengen[0] == 0 and laengen[-1] == Fr(1, 34)


def test_randsumme_hoechstens_drei_halbe_fuer_jedes_normale_mediannullrauschen():
    u = _zufall(4, 4 * 60)
    zb, _ = X.zeilen(*X.struktur(33, 1))
    for i in range(60):
        tm, ts = 0.9 + 0.1 * u[4 * i], 0.05 * u[4 * i + 1]
        s1, s2 = 10 ** (-3 + 2 * u[4 * i + 2]), 10 ** (-3 + 3 * u[4 * i + 3])
        assert N.randhaeufigkeiten(zb, tm, ts, s1, s2)[2] <= 1.5 + 1e-9


def test_randsumme_ist_eins_bei_gleichem_symmetrischem_rauschen():
    u = _zufall(5, 60)
    zb, _ = X.zeilen(*X.struktur(33, 1))
    for i in range(20):
        s = 10 ** (-3 + 2 * u[3 * i])
        assert N.randhaeufigkeiten(zb, 0.9 + 0.1 * u[3 * i + 1], 0.05 * u[3 * i + 2], s, s)[2] == pytest.approx(1.0, abs=1e-12)


def test_gemeinsame_haeufigkeit_waechst_mit_der_korrelation():
    rs = [0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.99, 1.0]
    werte = [N.orthant(r) for r in rs]
    assert all(x < y for x, y in zip(werte, werte[1:]))
    assert werte[0] == 0.25 and werte[-1] == pytest.approx(0.5)                  # r = 1: Orthantformel 1/2
    zb, _ = X.zeilen(*X.struktur(33, 1))
    sim = [N.simuliere(77, 1000, 100, zb, 33 / 34, 0.0, 0.01, 0.01, r)[2].mean() / 100 for r in (0.0, 0.9)]
    assert sim[1] > sim[0] + 0.1


def test_gleicher_zufalls_seed_gibt_dieselbe_ausgabe_und_ein_anderer_eine_andere():
    zb, _ = X.zeilen(*X.struktur(33, 1))
    e1 = N.simuliere(5, 50, 30, zb, 0.98, 0.01, 0.01, 0.01, 0.3)
    e2 = N.simuliere(5, 50, 30, zb, 0.98, 0.01, 0.01, 0.01, 0.3)
    e3 = N.simuliere(6, 50, 30, zb, 0.98, 0.01, 0.01, 0.01, 0.3)
    assert all((p == q).all() for p, q in zip(e1, e2))
    assert not all((p == q).all() for p, q in zip(e1, e3))


def test_rdu_muster_aendert_sich_nicht_beim_skalieren_und_verschieben_der_betraege():
    code0, _ = R.muster_gitter(X.KT, 33, 1)
    for lam, beta in ((3, 0), (1, 500), (7, -100), (2, 40)):
        x = tuple(lam * v + beta for v in X.KT)
        code, _ = R.muster_gitter(x, 33, 1)
        assert (code == code0).all(), (lam, beta)


def test_rdu_ohne_verzerrung_gamma_eins_gibt_nie_bc():
    code, _ = R.muster_gitter(X.KT, 33, 1)
    spalte = int(np.where(R.GAMMA_GITTER == 1.0)[0][0])
    assert not (code[:, spalte] == 0).any()


def test_alpha_maxmin_schwelle_und_ellsberg_haengen_nicht_vom_gewinn_w_ab():
    ref = AM.alpha_zaehlung()
    u = _zufall(8, 40)
    for w in (1, 7, 10, 100):
        for i in range(20):
            k, m = sorted((int(u[2 * i] * 61), int(u[2 * i + 1] * 61)))
            r1 = AM.urne_wahlen(Fr(k, 90), Fr(m, 90), Fr(3, 4), 1)[:2]
            assert AM.urne_wahlen(Fr(k, 90), Fr(m, 90), Fr(3, 4), w)[:2] == r1
        assert [k for k in range(101) if all(AM.urne_wahlen(*AM.URNE_VOLL, Fr(k, 100), w)[:2])] == ref


def test_eine_wahrscheinlichkeit_reicht_nie_fuer_beide_ellsberg_wahlen():
    for k in range(0, 2001, 7):
        ab, dc = AM.prior_zeilen(Fr(k, 3000))
        assert ab + dc == 0 and not (ab > 0 and dc > 0)


def test_randfaelle_intervall_einzelprior_volles_intervall_und_n_gleich_eins():
    # l = u: Einzelprior; bei 1/3 beide Wetten gleichwertig, sonst genau eine der beiden Wahlen
    assert AM.urne_wahlen(Fr(1, 3), Fr(1, 3), 1)[:2] == (False, False)
    assert AM.urne_wahlen(Fr(1, 4), Fr(1, 4), 1)[:2] == (True, False)
    # volles Intervall [0, 2/3]: Maxmin erklärt beide
    assert AM.urne_wahlen(*AM.URNE_VOLL, 1)[:2] == (True, True)
    # n = 1 Befragte
    zb, _ = X.zeilen(*X.struktur(33, 1))
    xb, xc, xbc = N.simuliere(3, 20, 1, zb, 0.98, 0.01, 0.01, 0.01, 0.0)
    assert xb.shape == (20,) and set(np.unique(xb)) <= {0, 1} and (xbc <= np.minimum(xb, xc)).all()


def test_cvar_gleichstand_bei_kleinem_niveau_wird_nicht_als_muster_gezaehlt():
    a, b, c = X.struktur(33, 1)
    z = X.cvar_zaehlung(X.KT, a, b, c)
    assert z["Gleichstand"] >= 660 and z["BC"] == 0 and z["AD"] == 0 and sum(z.values()) == 1000
    # ε ≤ 0,66: C und D haben beide die schlechteste Masse bei x0
    A, B, C, D = X.lotterien(X.KT, a, b, c)
    assert X.cvar_gewinn(C, Fr(66, 100)) == X.cvar_gewinn(D, Fr(66, 100)) == 0

"""Claims-Tests: jede Zahl der README steht hier (Zahl → Test; exakt nur in Brüchen, Neu-Rechnungen als Band: Zählungen ± 2 bis ± 3, Anteile ± 0,01, Floats relativ 1e-9).

Die Zahlen gelten in diesem Modell: drei Ergebnisse, a = 33 %, b = 1 %, Kapazitätsvariante (−100 / 190 / 200 GE, ausgedacht), soweit nicht anders genannt."""

from fractions import Fraction as Fr

import numpy as np
import pytest

import egr_allais as X
import egr_ambiguity as AM
import egr_constants as C
import egr_evaluation as ev
import egr_noise as N
import egr_rdu as R
import egr_rngvec as V

A, B, CC = Fr(33, 100), Fr(1, 100), Fr(66, 100)


def test_zeilen_von_hand():
    zb, zc = X.zeilen(A, B, CC)
    lots = X.lotterien(X.KAPAZITAET, A, B, CC)
    assert [sum(p * v for v, p in L) for L in lots] == [Fr(952, 5), 190, -1, Fr(-7, 5)]      # 190,4 / 190 / −1 / −1,4
    assert zb == (Fr(-1, 100), Fr(17, 50), Fr(-33, 100)) and zc == (Fr(1, 100), Fr(-17, 50), Fr(33, 100))
    assert X.zeilensumme(zb, zc) == (0, 0, 0)
    assert X.t_schwelle(A, B) == Fr(33, 34) and round(33 / 34, 4) == 0.9706
    assert X.muster_aus_u(X.KAPAZITAET, A, B, CC, lambda v: Fr(v)) == "AC"


def test_zeilensumme_in_zufallsstrukturen():
    u = V.uniform_array(160101, 3 * 10000)
    treffer = 0
    for i in range(10000):
        nenner = (10, 20, 100, 1000)[int(u[3 * i] * 4)]
        ka = 1 + int(u[3 * i + 1] * (nenner - 2))                      # 1 .. nenner − 2
        kb = 1 + int(u[3 * i + 2] * (nenner - ka - 1))                 # 1 .. nenner − ka − 1, also c >= 1/nenner
        a, b = Fr(ka, nenner), Fr(kb, nenner)
        zb, zc = X.zeilen(a, b, 1 - a - b)
        treffer += all(v == 0 for v in X.zeilensumme(zb, zc))
    assert treffer == 10000


def test_wechselpunkt():
    assert X.rho_a(X.KAPAZITAET, A, B) == pytest.approx(1183.8, abs=0.05)
    assert X.rho_a(X.KT, A, B) == pytest.approx(4107.8, abs=0.05)
    assert float(X.t_cara(X.KAPAZITAET, 1e9)) == pytest.approx(29 / 30, abs=1e-6)
    assert Fr(X.KT[1] - X.KT[0], X.KT[2] - X.KT[0]) == Fr(24, 25)


def test_lp_spielraum():
    assert X.lp_spielraum(*X.zeilen(A, B, CC)) < 1e-9
    u = V.uniform_array(160101, 600)
    groesster = 0.0
    for i in range(300):
        ka, kb = 1 + int(u[2 * i] * 59), 1 + int(u[2 * i + 1] * 39)
        if 100 - ka - kb >= 1:
            a, b, c = X.struktur(ka, kb)
            groesster = max(groesster, X.lp_spielraum(*X.zeilen(a, b, c)))
    assert groesster < 1e-9


def test_zufallsvektoren():
    norm, unn = X.zufallsvektoren(160102, 1_000_000, A, B, CC)
    assert norm["BC"] == norm["AD"] == unn["BC"] == unn["AD"] == 0
    assert abs(norm["BD"] - 29_643) <= 2 and abs(norm["AC"] - 970_357) <= 2               # bitgleich im SplitMix64-Strom, Band ± 2
    assert abs(norm["BD"] - 1e6 / 34) < 600                                                # erwartet 29 412 (Band ± 600)
    assert abs(unn["AC"] - 500_355) <= 2 and abs(unn["BD"] - 499_645) <= 2


def test_funktionsfamilien():
    z, n = X.familien_zaehlung(X.KT, A, B, CC)
    assert n == 1400 and z["BC"] == z["AD"] == 0 and abs(z["AC"] - 585) <= 2 and abs(z["BD"] - 815) <= 2
    z, n = X.familien_zaehlung(X.KAPAZITAET, A, B, CC)
    assert n == 1400 and z["BC"] == z["AD"] == 0 and abs(z["AC"] - 652) <= 2 and abs(z["BD"] - 748) <= 2
    assert X.vermoegen_standard(-100) == 150.0 and X.vermoegen_standard(0) == 1.0


def test_strukturbruch():
    erwartet = {Fr(34, 100): 0, Fr(335, 1000): Fr(33, 2278), Fr(33, 100): Fr(1, 34), Fr(32, 100): Fr(1, 34), Fr(30, 100): Fr(1, 34), Fr(35, 100): 0}
    for q, laenge in erwartet.items():
        assert X.fenster(A, B, CC, q)[2] == laenge, q
        assert (X.lp_spielraum(*X.zeilen(A, B, CC, q)) > 1e-9) == (laenge > 0), q
    assert round(float(Fr(33, 2278)) * 100, 2) == 1.45 and round(100 / 34, 2) == 2.94


def test_randsumme():
    zb, _ = X.zeilen(A, B, CC)
    assert N.randhaeufigkeiten(zb, 0.98, 0.01, 0.01, 0.01)[2] == pytest.approx(1.0, abs=1e-12)
    for ratio in (0.1, 10.0, 100.0):
        assert N.randhaeufigkeiten(zb, 0.98, 0.005, 0.003, 0.003 * ratio)[2] <= 1.5


def test_orthant():
    assert [round(N.orthant(r), 4) for r in (0.0, 0.5, 0.9, 0.99)] == [0.25, 0.3333, 0.4282, 0.4775]


def test_kt_beispielwerte():
    assert (N.KT_B, N.KT_C, N.KT_SUMME) == (59, 60, Fr(119, 72))
    assert round(float(N.KT_SUMME), 3) == 1.653
    se = N.standardfehler_summe(72, 59, 60)
    assert round(se, 4) == 0.0631 and round((119 / 72 - 1.5) / se, 2) == 2.42
    assert round(float(N.ueberschreitung_exakt(72, Fr(3, 4), 119)), 4) == 0.0188
    assert N.KT_SUMME - 1 == Fr(47, 72) and round(47 / 72, 3) == 0.653


def test_preset_rauschen():
    p = C.PRESETS["Rauschen (je 72 Personen)"]
    e = ev.exp3(C.DEFAULT_SEED, 33, 1, p["e3_tmean"], p["e3_tsd"], p["e3_s"], p["e3_ratio"], 0.0, 72)
    assert e["summe"] == pytest.approx(1.281, abs=0.001)
    assert abs(e["sim_bc"] - 0.372) < 0.01
    assert e["ueber_kt"] == 0 and e["wiederholungen"] == 1000
    standard = ev.exp3(C.DEFAULT_SEED, 33, 1, 0.98, 0.01, 0.01, 1.0, 0.0, 72)
    assert standard["summe"] == pytest.approx(1.0, abs=1e-12)                 # Standard der App: gleiches Rauschen, Summe genau 1


def test_rdu_werte():
    va, vb, vc, vd = (float(v) for v in R.werte_abcd(X.KT, 33, 1, 0.88, 0.61))
    assert (va, vb, vc, vd) == pytest.approx((871.30, 943.16, 326.75, 320.12), abs=0.01)
    assert vb > va and vc > vd                                                # Muster (B, C)


def test_rdu_gitter():
    assert R.N_ZELLEN == 1815 and R.GAMMA_GITTER.size == 121 and R.ALPHA_GITTER.size == 15
    code, gleich = R.muster_gitter(X.KT, 33, 1)
    z = R.zaehlung(code)
    assert gleich == 0                                                        # README: im Gitter kein Gleichstand, die Zählregel (A bzw. D) ändert nichts
    gam = np.broadcast_to(R.GAMMA_GITTER[None, :], code.shape)
    assert (gam[code == 0] < 1).all() and (gam[code == 1] > 1).all()          # README: (B, C) nur bei γ < 1, (A, D) nur bei γ > 1
    for m, n in {"BC": 920, "AD": 441, "BD": 118, "AC": 336}.items():
        assert abs(z[m] - n) <= 3, (m, z[m])
    code, gleich_k = R.muster_gitter(X.KAPAZITAET, 33, 1)
    z = R.zaehlung(code)
    assert gleich_k == 0
    assert (gam[code == 0] < 1).all() and (gam[code == 1] > 1).all()
    for m, n in {"BC": 877, "AD": 511, "BD": 287, "AC": 140}.items():
        assert abs(z[m] - n) <= 3, (m, z[m])
    code, _ = R.muster_gitter(X.KT, 33, 1)
    zeile = list(R.ALPHA_GITTER).index(1.0)
    gs = R.GAMMA_GITTER[code[zeile] == 0]
    assert (gs.min(), gs.max()) == (0.30, 0.92) and abs(gs.size - 63) <= 2 and R.GAMMA_GITTER.size == 121
    assert not (code[:, list(R.GAMMA_GITTER).index(1.0)] == 0).any()          # bei γ = 1 nie (B, C)
    code_k, _ = R.muster_gitter(X.KAPAZITAET, 33, 1)                          # Kapazitätsvariante: Bereich bei α = 1 reicht weiter (README: 0,30 bis 0,96, 67 Werte)
    gk = R.GAMMA_GITTER[code_k[zeile] == 0]
    assert (gk.min(), gk.max()) == (0.30, 0.96) and gk.size == 67


def test_zweites_paar():
    s3, r4 = R.problem34_gitter()
    sr = s3 & r4
    assert abs(int(sr.sum()) - 832) <= 3
    code_kt, _ = R.muster_gitter(X.KT, 33, 1)
    code_kap, _ = R.muster_gitter(X.KAPAZITAET, 33, 1)
    assert int((sr & (code_kt == 0)).sum()) == int(sr.sum())                  # K/T-Beträge: alle in den (B, C)-Zellen
    assert abs(int((sr & (code_kap == 0)).sum()) - 776) <= 3                  # Kapazitätsvariante: 776 von 832
    assert R.problem34_ein_punkt(0.88, 0.61) == (True, True)


def test_rechenfalle():
    u = V.uniform_array(160106, 2000 * 10).reshape(2000, 10)
    mit = ohne = 0.0
    for i in range(2000):
        xs = sorted({int(v * 5000) for v in u[i, :4]} | {1, 2, 3, 4})[:4]
        p = u[i, 4:8] + 1e-3
        p = p / p.sum()
        lot = dict(zip(xs, p))
        g, al = 0.3 + 1.2 * u[i, 8], 0.5 + 0.7 * u[i, 9]

        def v(x, al=al):
            return x**al

        mit = max(mit, abs(R.rdu_float(lot, v, g, True) - R.rdu_choquet(lot, v, g, True)))
        ohne = max(ohne, abs(R.rdu_float(lot, v, g, False) - R.rdu_choquet(lot, v, g, False)))
    assert mit <= 1e-14
    assert 1e-5 < ohne < 1e-4 and round(ohne, 6) == pytest.approx(4.8e-5, abs=2e-6)


def test_cvar():
    z = X.cvar_zaehlung(X.KT, A, B, CC)
    assert z == {"BC": 0, "AD": 0, "BD": 249, "AC": 90, "Gleichstand": 661}
    z = X.cvar_zaehlung(X.KAPAZITAET, A, B, CC)
    assert z == {"BC": 0, "AD": 0, "BD": 299, "AC": 40, "Gleichstand": 661}
    assert 1000 - 661 == 339
    # README: 660 Niveaus ε <= 0,66 (Frage 2) plus ein Niveau mit gleichen Werten in beiden Fragen: ε = 0,91 (K/T-Beträge), ε = 0,96 (Kapazitätsvariante)
    for x, k_extra in ((X.KT, 910), (X.KAPAZITAET, 960)):
        A_, B_, C_, D_ = X.lotterien(x, A, B, CC)
        gleich = {k for k in range(1, 1001) if X.cvar_gewinn(B_, Fr(k, 1000)) == X.cvar_gewinn(A_, Fr(k, 1000)) or X.cvar_gewinn(C_, Fr(k, 1000)) == X.cvar_gewinn(D_, Fr(k, 1000))}
        assert gleich == set(range(1, 661)) | {k_extra}
        e = Fr(k_extra, 1000)
        assert X.cvar_gewinn(A_, e) == X.cvar_gewinn(B_, e) and X.cvar_gewinn(C_, e) == X.cvar_gewinn(D_, e)


def test_ellsberg_prior():
    assert all(sum(AM.prior_zeilen(Fr(k, 3000))) == 0 for k in range(2001))
    z = AM.prior_zaehlung()
    assert z == {"beide": 0, "nur_AB": 1000, "nur_DC": 1000, "gleich": 1, "n": 2001}
    assert AM.prior_zeilen(Fr(1, 3)) == (0, 0)


def test_ellsberg_mengen():
    mm = AM.urne_regelwerte(*AM.URNE_VOLL, 1)
    assert mm == {"A": Fr(1, 3), "B": 0, "C": Fr(1, 3), "D": Fr(2, 3)}
    ks = AM.alpha_zaehlung()
    assert ks == list(range(51, 101)) and len(ks) == 50
    erkl, alle = AM.intervall_zaehlung()
    assert (erkl, alle) == (900, 1891) and round(900 / 1891 * 100, 1) == 47.6
    assert Fr(1, 9) / Fr(2, 9) == Fr(1, 2)                                      # Fläche im Kontinuum


def test_kapazitaet_spanne():
    assert AM.p_schwelle() == Fr(13, 30) and round(13 / 30, 4) == 0.4333
    z = AM.kap_intervall_zaehlung()
    assert z["alle"] == 1891 and z["regel_ok"] == 1891 and z["innen"] == 884

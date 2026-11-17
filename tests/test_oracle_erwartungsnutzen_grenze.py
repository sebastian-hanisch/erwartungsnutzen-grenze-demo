"""Orakel-Tests (ORACLE-PLAYBOOK §5, §6): jede Kernroutine gegen einen anderen Rechenweg.

Allais-Paar: Zeilen in Brüchen gegen Auswertung echter Nutzenfunktionen (math.exp, Potenz); Schwelle geschlossen gegen LP (mit Monotoniezeilen) gegen Gitter; Wechselpunkt ρ_A gegen die Gleichung.
Rauschen: Orthantformel gegen scipy.stats.multivariate_normal gegen Simulation (Band); Randsumme je Person gegen numerisch integrierte schiefe Rauschverteilung; Überschreitungswahrscheinlichkeit
exakt in Brüchen gegen scipy.stats.binom. Rangabhängiger Wert: zweite Formel (Choquet, aufsteigend, mit Glättung) und die Zahlen 871,30 / 943,16 / 326,75 / 320,12 der früheren Messung.
Ellsberg: Maxmin gegen Minimierung über ein Prior-Raster; α-Maxmin gegen die Handformel α > 1/2.
Alle Zählungen aus der Neu-Rechnung als Band (Zählungen ± 2, Anteile ± 0,01), exakt nur, was in Brüchen gerechnet ist."""

import math
from fractions import Fraction as Fr

import numpy as np
import pytest
from scipy import optimize, stats

import egr_allais as X
import egr_ambiguity as AM
import egr_noise as N
import egr_rdu as R
import egr_rngvec as V

A33, B1, C66 = Fr(33, 100), Fr(1, 100), Fr(66, 100)


# --- Allais-Paar -----------------------------------------------------------------------------------------------------------------------------

def _cara_u(x0, rho):
    return lambda v: -math.exp(-(v - x0) / rho)


def _potenz_u(w0, g):
    if abs(g - 1) < 1e-9:
        return lambda v: math.log(w0 + v)
    return lambda v: (w0 + v) ** (1 - g) / (1 - g)


def _normiert(u, x):
    u0, u2 = u(x[0]), u(x[2])
    return lambda v: (u(v) - u0) / (u2 - u0)


@pytest.mark.parametrize("x, w0", [(X.KT, 1.0), (X.KAPAZITAET, 150.0)])
def test_zaehlung_der_funktionsfamilien_gegen_einzelauswertung(x, w0):
    """Orakel: jede der 1400 Funktionen einzeln mit math.exp bzw. Potenz in Gleitkomma ausgewertet, EU der vier Lotterien, Muster mit Toleranz 1e-12."""
    fam = {"BC": 0, "AD": 0, "BD": 0, "AC": 0, "Gleichstand": 0}
    funktionen = [_cara_u(x[0], r) for r in X.RHO_GITTER] + [_potenz_u(w0, g) for g in X.GAMMA_GITTER]
    for u in funktionen:
        m = X.muster_aus_u(x, A33, B1, C66, _normiert(u, x), tol=1e-12)
        fam["Gleichstand" if "=" in m else m] += 1
    z, n = X.familien_zaehlung(x, A33, B1, C66, w0)
    assert n == 1400 and sum(fam.values()) == 1400
    assert z["BC"] == fam["BC"] == 0 and z["AD"] == fam["AD"] == 0
    assert abs(z["AC"] - fam["AC"]) <= 2 and abs(z["BD"] - fam["BD"]) <= 2


def test_zeilensumme_null_gegen_eu_der_nutzenfunktionen():
    """EU(B) − EU(A) und EU(C) − EU(D) einer echten Nutzenfunktion sind genau gespiegelt (Summe 0 auf 1e-12), für jede Funktion."""
    A, B, C, D = X.lotterien(X.KAPAZITAET, A33, B1, C66)
    for u in [_cara_u(-100, r) for r in (30.0, 300.0, 1183.0, 1e5)] + [_potenz_u(150.0, g) for g in (0.2, 0.9, 1.0, 3.0, 8.0)]:
        un = _normiert(u, X.KAPAZITAET)
        s = (X.eu(B, un) - X.eu(A, un)) + (X.eu(C, un) - X.eu(D, un))
        assert abs(float(s)) < 1e-12


def test_schwelle_geschlossen_gegen_lp_und_gitter():
    t = np.linspace(0, 1, 1_000_001)
    for q in (Fr(34, 100), Fr(335, 1000), Fr(33, 100), Fr(32, 100), Fr(30, 100), Fr(35, 100)):
        lo, hi, laenge = X.fenster(A33, B1, C66, q)
        gitter = float(np.sum((t > 33 / 34) & (t < 0.33 / float(q)))) / 1e6
        assert abs(float(laenge) - gitter) < 1e-5, q
        eps = X.lp_spielraum(*X.zeilen(A33, B1, C66, q))
        assert (eps > 1e-9) == (laenge > 0), q
    # LP ohne Monotoniezeilen findet bei verletzter Struktur Scheinlösungen (u fallend): mit Zeilen nicht
    zb, zc = X.zeilen(A33, B1, C66, Fr(33, 100))
    assert X.lp_spielraum(zb, zc) == pytest.approx(0.0049253731343283, abs=1e-9)


def test_lp_spielraum_der_exakten_struktur_ist_null_in_zufallsstrukturen():
    u = V.uniform_array(160101, 600)
    groesster = 0.0
    for i in range(300):
        ka = 1 + int(u[2 * i] * 59)
        kb = 1 + int(u[2 * i + 1] * 39)
        if 100 - ka - kb < 1:
            continue
        a, b, c = X.struktur(ka, kb)
        groesster = max(groesster, X.lp_spielraum(*X.zeilen(a, b, c)))
    assert groesster < 1e-9


def test_rho_a_gegen_unabhaengige_nullstellensuche(kap):
    x, a, b, _ = kap
    ts = 33 / 34

    def f(r):
        e = lambda v: math.exp(-(v - x[0]) / r)  # noqa: E731
        return (1 - e(x[1])) / (1 - e(x[2])) - ts

    ref = optimize.brentq(f, 100.0, 1e6, xtol=1e-12, rtol=1e-14)
    assert X.rho_a(x, a, b) == pytest.approx(ref, rel=1e-12)
    assert ref == pytest.approx(1183.756, abs=1e-3)


def test_zufallsvektoren_zaehlung_im_band(kap):
    _, a, b, c = kap
    norm, unn = X.zufallsvektoren(160102, 1_000_000, a, b, c)
    assert norm["BC"] == norm["AD"] == unn["BC"] == unn["AD"] == 0
    assert abs(norm["BD"] - 1e6 / 34) < 600                   # normiert: Anteil 1/34
    assert abs(unn["BD"] / 1e6 - 0.5) < 0.01                  # unnormiert: etwa die Hälfte


# --- Rauschen --------------------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("r", [0.0, 0.5, 0.9, 0.99])
def test_orthantformel_gegen_scipy_und_simulation(r):
    ref = stats.multivariate_normal(mean=[0, 0], cov=[[1, r], [r, 1]]).cdf([0, 0])
    assert N.orthant(r) == pytest.approx(ref, abs=1e-3)
    zb, _ = X.zeilen(A33, B1, C66)
    _, _, xbc = N.simuliere(160105, 1000, 200, zb, 33 / 34, 0.0, 0.01, 0.01, r)     # 200 000 Befragte, d = 0
    assert abs(xbc.sum() / 200_000 - N.orthant(r)) < 0.004


def test_maximum_von_bc_ueber_d_ist_die_orthantformel():
    for r in (0.0, 0.5, 0.9):
        mvn = stats.multivariate_normal(mean=[0, 0], cov=[[1, r], [r, 1]])
        gmax = max(mvn.cdf([dd, -dd]) for dd in np.linspace(-3, 3, 61))
        assert gmax == pytest.approx(N.orthant(r), abs=1e-3)


def test_randsumme_je_person_hoechstens_drei_halbe_bei_schiefem_rauschen():
    """Orakel: schiefes Rauschen mit Median 0 (verschobene Gammaverteilung), Überlebensfunktionen numerisch aus scipy, 200 000 Personen."""
    u = V.uniform_array(160104, 5 * 200_000).reshape(-1, 5)
    d = (V.normal_matrix(160104, 200_000, 1)[:, 0]) * np.array([0.01, 0.1, 1.0, 5.0])[(u[:, 0] * 4).astype(int)]
    k_ = 0.3 + u[:, 1] * 4.7
    th = 0.01 + u[:, 2] * 2.99
    med = stats.gamma.median(k_, scale=th)
    p_b = stats.gamma.sf(-d + med, k_, scale=th)
    p_c = stats.gamma.sf(d + med, k_, scale=th)
    s = p_b + p_c
    assert s.max() <= 1.5 + 1e-12 and s.min() >= 1.0 - 1e-12
    assert s.max() > 1.2                                       # die Schranke wird annähernd erreicht, nicht nur eingehalten


def test_randsumme_gleiches_symmetrisches_rauschen_ist_genau_eins():
    zb, _ = X.zeilen(A33, B1, C66)
    for tm, ts in ((0.97, 0.0), (0.98, 0.01), (0.93, 0.03)):
        p_b, p_c, s = N.randhaeufigkeiten(zb, tm, ts, 0.02, 0.02)
        assert s == pytest.approx(1.0, abs=1e-12)


def test_zweipunktrauschen_erreicht_drei_halbe_exakt():
    """Gegenbeispiel zur Schärfe der Schranke (aufgezählt, in Brüchen): e1 ≡ 0 und e2 = ±M mit je 1/2 (Median 0), d > 0: P(B) = 1 und P(C) = 1/2, Summe genau 3/2."""
    d, m = Fr(1, 100), Fr(1, 10)
    e1 = [(Fr(0), Fr(1))]
    e2 = [(m, Fr(1, 2)), (-m, Fr(1, 2))]
    p_b = sum(p for e, p in e1 if d + e > 0)
    p_c = sum(p for e, p in e2 if -d + e > 0)
    assert (p_b, p_c) == (1, Fr(1, 2)) and p_b + p_c == N.SCHRANKE


def test_ueberschreitung_exakt_gegen_scipy_binom_und_handwerte():
    n = 72
    k = np.arange(n + 1)
    pm = stats.binom.pmf(k, n, 0.75)
    ref = float(np.convolve(pm, pm)[119:].sum())
    ex = N.ueberschreitung_exakt(n, Fr(3, 4), 119)
    assert float(ex) == pytest.approx(ref, abs=1e-12)
    assert Fr(1, 100) < ex < Fr(2, 100)
    wert, p1 = N.groesste_ueberschreitung(n, 119)
    assert wert == pytest.approx(0.0188, abs=5e-5) and p1 == pytest.approx(0.75, abs=1e-9)


def test_kt_beispielwerte_aus_dem_quellenbericht_rechnen_sich(kap):
    assert (N.KT_B, N.KT_C) == (59, 60) and N.KT_SUMME == Fr(119, 72)
    assert N.KT_SUMME - N.SCHRANKE == Fr(11, 72) and N.KT_SUMME - 1 == Fr(47, 72)
    se = N.standardfehler_summe(72, 59, 60)
    assert se == pytest.approx(0.0631, abs=5e-4)
    assert (float(N.KT_SUMME) - 1.5) / se == pytest.approx(2.42, abs=0.02)


def test_randhaeufigkeiten_rechnung_gegen_simulation_im_band():
    zb, _ = X.zeilen(A33, B1, C66)
    for tm, ts, s1, s2 in ((0.98, 0.01, 0.01, 0.01), (0.98, 0.005, 0.003, 0.03)):
        p_b, p_c, _ = N.randhaeufigkeiten(zb, tm, ts, s1, s2)
        xb, xc, _ = N.simuliere(160109, 1000, 200, zb, tm, ts, s1, s2, 0.0)
        assert abs(xb.sum() / 200_000 - p_b) < 0.01 and abs(xc.sum() / 200_000 - p_c) < 0.01


# --- Rangabhängiger Wert -----------------------------------------------------------------------------------------------------------------------

def test_rdu_zahlen_der_fruehen_messung():
    va, vb, vc, vd = (float(v) for v in R.werte_abcd(X.KT, 33, 1, 0.88, 0.61))
    assert (va, vb, vc, vd) == pytest.approx((871.30, 943.16, 326.75, 320.12), abs=0.01)


def test_rdu_zweite_formel_mit_glaettung_und_die_falle_ohne(kap):
    """2000 Zufallslotterien (vier Ergebnisse, normierte Gleitkomma-Wahrscheinlichkeiten): Choquet-Form gegen absteigende Summe."""
    u = V.uniform_array(160106, 2000 * 10).reshape(2000, 10)
    mit, ohne = 0.0, 0.0
    for i in range(2000):
        xs = sorted({int(v * 5000) for v in u[i, :4]} | {1, 2, 3, 4})[:4]
        p = u[i, 4:8] + 1e-3
        p = p / p.sum()
        lot = dict(zip(xs, p))
        g, al = 0.3 + 1.2 * u[i, 8], 0.5 + 0.7 * u[i, 9]

        def v(x, al=al):
            return x**al

        ch = R.rdu_choquet(lot, v, g, glaetten=True)
        mit = max(mit, abs(R.rdu_float(lot, v, g, glaetten=True) - ch))
        ohne = max(ohne, abs(R.rdu_float(lot, v, g, glaetten=False) - R.rdu_choquet(lot, v, g, glaetten=False)))
    assert mit < 1e-9
    assert ohne > 1e-6                                          # die Falle ist real: ohne Glättung weichen die beiden Wege voneinander ab


def test_rdu_hundertstel_gegen_float_rechnung():
    """Die ganzzahlige Rechnung in Hundertsteln stimmt mit der Gleitkomma-Form (mit Glättung) auf 1e-9 überein."""
    A, B, C, D = R.lotterien_hundertstel(X.KT, 33, 1)
    for L in (A, B, C, D):
        lot = {x: p / 100 for x, p in L}
        for al, g in ((0.88, 0.61), (1.0, 1.0), (0.5, 0.3), (1.2, 1.5)):
            fl = R.rdu_float(lot, lambda x, al=al: float(x) ** al, g, glaetten=True)
            assert float(R.rdu_hundertstel(L, 0, al, g)) == pytest.approx(fl, rel=1e-9, abs=1e-9)


def test_rdu_handwerte_mit_gesetzter_gewichtung(monkeypatch):
    """Gewichtung nur an den vier Stellen GESETZT (kein Befund): w(0,33) = 0,33, w(0,34) = 0,34, w(0,99) = 0,97, w(1) = 1; v linear. V(A) = 825 + 2400·0,64 = 2361."""
    gesetzt = {0.0: 0.0, 0.33: 0.33, 0.34: 0.34, 0.99: 0.97, 1.0: 1.0}
    monkeypatch.setattr(R, "w_gewicht", lambda p, g: np.asarray(gesetzt[round(float(p), 2)]))
    va, vb, vc, vd = (float(v) for v in R.werte_abcd(X.KT, 33, 1, 1.0, 1.0))
    assert (va, vb, vc, vd) == pytest.approx((2361.0, 2400.0, 825.0, 816.0), abs=1e-9)


def test_rdu_ohne_verzerrung_ist_der_erwartungswert():
    va, vb, vc, vd = (float(v) for v in R.werte_abcd(X.KT, 33, 1, 1.0, 1.0))
    assert (va, vb, vc, vd) == pytest.approx((2409.0, 2400.0, 825.0, 816.0), abs=1e-9)


# --- Ellsberg --------------------------------------------------------------------------------------------------------------------------------

def test_maxmin_ueber_intervall_gegen_minimierung_ueber_prior_raster():
    """Orakel: Minimum der Wettwerte über 6667 Priors p_B = k/10000 im Intervall; stimmt mit der Endpunktformel überein, auch für zufällige Intervalle des Rasters k/90."""
    u = V.uniform_array(160110, 2 * 40)
    for i in range(40):
        k, m = sorted((int(u[2 * i] * 61), int(u[2 * i + 1] * 61)))
        l, h = Fr(k, 90), Fr(m, 90)
        pbs = [Fr(j, 10000) for j in range(int(l * 10000), int(h * 10000) + 1)]
        mm = {"A": Fr(1, 3), "B": min(pbs), "C": min(1 - p for p in pbs), "D": Fr(2, 3)}
        regel = AM.urne_regelwerte(l, h, 1)
        assert regel["B"] == mm["B"] or abs(regel["B"] - mm["B"]) <= Fr(1, 10000)
        assert abs(regel["C"] - mm["C"]) <= Fr(1, 10000) and regel["A"] == mm["A"] and regel["D"] == mm["D"]
        assert (regel["A"] > regel["B"] and regel["D"] > regel["C"]) == (l < Fr(1, 3) < h)


def test_alpha_maxmin_gegen_die_handformel():
    """Handformel: A vor B genau bei 1/3 > (1 − α)·2/3, D vor C genau bei 2/3 > α/3 + (1 − α); beides genau für α > 1/2."""
    for k in range(101):
        al = Fr(k, 100)
        hand = Fr(1, 3) > (1 - al) * Fr(2, 3) and Fr(2, 3) > al / 3 + (1 - al)
        ab, dc, _ = AM.urne_wahlen(*AM.URNE_VOLL, al)
        assert (ab and dc) == hand == (al > Fr(1, 2))


def test_kapazitaetsfall_schwelle_und_regel_gegen_einzelrechnung():
    assert AM.p_schwelle() == Fr(13, 30) and AM.ew_g(Fr(13, 30)) == 30
    z = AM.kap_intervall_zaehlung()
    assert z["alle"] == 1891 and z["regel_ok"] == 1891 and z["innen"] == 884
    # Maxmin über [2/5, 1/2]: l < 13/30, also K; über [7/15, 1/2]: l > 13/30, also G
    assert not AM.kap_wahl(Fr(2, 5), Fr(1, 2), 1)[0] and AM.kap_wahl(Fr(7, 15), Fr(1, 2), 1)[0]

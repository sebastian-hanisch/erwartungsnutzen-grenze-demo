"""Rangabhängiger Wert mit Gewichtungsfunktion (nur Gewichtung): Gegenprobe zur Frage, was ein Modell erklärt und was es verbietet.

Ergebnisse absteigend sortiert, V(L) = Summe v(x_i) * [w(P_i) - w(P_(i-1))], P_i die Wahrscheinlichkeit, mindestens x_i zu erhalten; v(x) = (x - x_ref)^alpha mit x_ref dem schlechtesten
Ergebnis des Betragssatzes, w(p) = p^g / (p^g + (1 - p)^g)^(1/g) (Form nach Tversky/Kahneman 1992; alpha = 0,88 und g = 0,61 sind die dort angepassten Werte, zitiert nach Brandstätter u. a. 2006).
Kein Referenzpunkt außer x_ref, keine Verlustaversion, keine Schätzung von Parametern.

Rechenfalle (gemessen): die kumulierte Wahrscheinlichkeit der letzten Stufe kann in Gleitkomma 1 - 1e-16 statt 1 sein; w hat bei 1 für g < 1 eine unendlich steile Stelle.
Darum rechnen die Wahrscheinlichkeiten der Demo ganzzahlig in Hundertsteln (k/100 ist bei k = 100 genau 1.0); `rdu_float` ohne und mit Glättung dient dem Test."""

import numpy as np

from egr_allais import KT

# Problem 3 und 4 (Common-Ratio-Struktur; Beträge und Wahrscheinlichkeiten nach Kahneman/Tversky 1979, zitiert nach Brandstätter u. a. 2006): Wahrscheinlichkeiten in Hundertsteln
P3_SICHER = [(3000, 100)]
P3_RISKANT = [(4000, 80), (0, 20)]
P4_RISKANT = [(4000, 20), (0, 80)]
P4_NAHEZU_SICHER = [(3000, 25), (0, 75)]

GAMMA_GITTER = np.round(np.arange(0.30, 1.5001, 0.01), 2)     # 121 Werte
ALPHA_GITTER = np.round(np.arange(0.50, 1.2001, 0.05), 2)     # 15 Werte
N_ZELLEN = GAMMA_GITTER.size * ALPHA_GITTER.size              # 1815
TOL = 1e-12


def w_gewicht(p, gamma):
    """w(p); p und gamma als Felder (Broadcast); w(0) = 0, w(1) = 1."""
    p = np.asarray(p, dtype=float)
    gamma = np.asarray(gamma, dtype=float)
    inner = np.where((p > 0) & (p < 1), p, 0.5)
    g = np.where((p > 0) & (p < 1), gamma, 1.0)
    w = inner**g / (inner**g + (1 - inner) ** g) ** (1.0 / g)
    return np.where(p <= 0, 0.0, np.where(p >= 1, 1.0, w))


def rdu_hundertstel(lot, x_ref, alpha, gamma):
    """Rangabhängiger Wert einer Lotterie [(Ergebnis, Hundertstel)] (Summe 100), vektorisiert über alpha und gamma (Broadcast)."""
    alpha = np.asarray(alpha, dtype=float)
    gamma = np.asarray(gamma, dtype=float)
    gesamt = sum(k for _, k in lot)
    if gesamt != 100:
        raise ValueError("Hundertstel müssen sich zu 100 addieren")
    wert = 0.0
    kum = 0
    for x, k in sorted(lot, key=lambda xk: -xk[0]):
        neu = kum + k
        wert = wert + np.power(float(x - x_ref), alpha) * (w_gewicht(neu / 100.0, gamma) - w_gewicht(kum / 100.0, gamma))
        kum = neu
    return wert


def lotterien_hundertstel(x, a_pct, b_pct):
    """A, B, C, D der Allais-Struktur mit Wahrscheinlichkeiten in Hundertsteln (a + b + c = 100)."""
    x0, x1, x2 = x
    c_pct = 100 - a_pct - b_pct
    return (
        [(x2, a_pct), (x1, c_pct), (x0, b_pct)],
        [(x1, 100)],
        [(x2, a_pct), (x0, b_pct + c_pct)],
        [(x1, 100 - c_pct), (x0, c_pct)],
    )


def werte_abcd(x, a_pct, b_pct, alpha, gamma):
    A, B, C, D = lotterien_hundertstel(x, a_pct, b_pct)
    return tuple(rdu_hundertstel(L, x[0], alpha, gamma) for L in (A, B, C, D))


def muster_gitter(x, a_pct, b_pct, alphas=ALPHA_GITTER, gammas=GAMMA_GITTER):
    """Code 0 bis 3 je Zelle (Zeilen alpha, Spalten gamma) für die Muster (B,C), (A,D), (B,D), (A,C) (Reihenfolge egr_allais.MUSTER) und die Zahl der Gleichstände (|Differenz| <= 1e-12).
    Gleichstand zählt in Frage 1 als A und in Frage 2 als D (nicht als B bzw. C)."""
    va, vb, vc, vd = werte_abcd(x, a_pct, b_pct, alphas[:, None], gammas[None, :])
    b = vb > va + TOL
    c = vc > vd + TOL
    code = np.where(b & c, 0, np.where(~b & ~c, 1, np.where(b & ~c, 2, 3)))
    gleich = int(np.sum((np.abs(vb - va) <= TOL) | (np.abs(vc - vd) <= TOL)))
    return code, gleich


def zaehlung(code):
    return {m: int(np.sum(code == i)) for i, m in enumerate(("BC", "AD", "BD", "AC"))}


def muster_ein_punkt(x, a_pct, b_pct, alpha, gamma):
    va, vb, vc, vd = (float(v) for v in werte_abcd(x, a_pct, b_pct, alpha, gamma))
    return ("B" if vb > va + TOL else "A") + ("C" if vc > vd + TOL else "D"), (va, vb, vc, vd)


def problem34_gitter(alphas=ALPHA_GITTER, gammas=GAMMA_GITTER):
    """Common-Ratio-Paar: (sicher gewählt in Problem 3?, riskantere gewählt in Problem 4?) je Zelle als zwei Wahrheitsfelder."""
    a, g = alphas[:, None], gammas[None, :]
    s3 = rdu_hundertstel(P3_SICHER, 0, a, g) > rdu_hundertstel(P3_RISKANT, 0, a, g) + TOL
    r4 = rdu_hundertstel(P4_RISKANT, 0, a, g) > rdu_hundertstel(P4_NAHEZU_SICHER, 0, a, g) + TOL
    return s3, r4


def problem34_ein_punkt(alpha, gamma):
    s3 = float(rdu_hundertstel(P3_SICHER, 0, alpha, gamma)) > float(rdu_hundertstel(P3_RISKANT, 0, alpha, gamma)) + TOL
    r4 = float(rdu_hundertstel(P4_RISKANT, 0, alpha, gamma)) > float(rdu_hundertstel(P4_NAHEZU_SICHER, 0, alpha, gamma)) + TOL
    return bool(s3), bool(r4)


# --- Zweite Formel und Gleitkomma-Falle (für Tests) ------------------------------------------------------------------------------------------

def _w_skalar(p, g):
    return float(w_gewicht(p, g))


def rdu_float(lot, v, g, glaetten=True):
    """Absteigende Summe mit Gleitkomma-Wahrscheinlichkeiten; mit glaetten=True wird eine kumulierte Summe nahe 1 auf genau 1 gesetzt."""
    kum, wert = 0.0, 0.0
    for x in sorted(lot, reverse=True):
        neu = kum + float(lot[x])
        if glaetten and abs(neu - 1) < 1e-12:
            neu = 1.0
        wert += v(x) * (_w_skalar(neu, g) - _w_skalar(kum, g))
        kum = neu
    return wert


def rdu_choquet(lot, v, g, glaetten=True):
    """Zweite Formel (aufsteigend, Choquet-Form): v(x_1) + Summe (v(x_i) - v(x_(i-1))) * w(P(mindestens x_i))."""
    xs = sorted(lot)
    gesamt = v(xs[0])
    for i in range(1, len(xs)):
        pge = sum(float(lot[x]) for x in xs[i:])
        if glaetten and abs(pge - 1) < 1e-12:
            pge = 1.0
        gesamt += (v(xs[i]) - v(xs[i - 1])) * _w_skalar(pge, g)
    return gesamt


KT_BETRAEGE = KT

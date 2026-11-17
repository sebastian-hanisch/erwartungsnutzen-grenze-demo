"""Das Paar mit gemeinsamer Konsequenz (Allais-Struktur) in Brüchen und mit Nutzenfunktionen.

Drei Ergebnisse x0 < x1 < x2 (in Geldeinheiten, GE), Wahrscheinlichkeiten a + b + c = 1. Vier Lotterien (jede als Liste von Paaren (Ergebnis, Wahrscheinlichkeit),
damit gleiche Beträge nicht verschmelzen):
    A = (x2: a, x1: c, x0: b),   B = (x1 sicher),   C = (x2: a, x0: b + c),   D = (x1: 1 - c, x0: c).
Frage 1 wählt zwischen B und A, Frage 2 zwischen C und D; das Muster ist das Paar der Wahlen, z. B. (B, C).
Erwartungsnutzen EU(L) = Summe p * u(x). Zeilen in (u0, u1, u2):  B > A  <=>  (-b, 1 - c, -a) . u > 0,  C > D  <=>  (b, -(1 - c), a) . u > 0.
Normierung u0 = 0, u2 = 1, t = u1 (zulässig: jede Zeile hat die Koeffizientensumme 0, also ändert u -> alpha u + beta keine Wahl).

Der Rechenweg dieses Moduls: Brüche (`fractions`) für Zeilen, Schwellen und Fenster; Gleitkomma nur für Nutzenfunktionen und Zählungen über viele Funktionen oder Vektoren.
Die Beträge der Kapazitätsvariante (-100 / 190 / 200 GE) sind AUSGEDACHT (kein Fall); die Beträge 0 / 2400 / 2500 und die Wahrscheinlichkeiten 33 / 66 / 1 % sind die Struktur
von Kahneman/Tversky 1979, Problem 1 und 2 (eine Variante des Beispiels von Allais mit kleineren Beträgen, nicht dessen Zahlen)."""

import math
from fractions import Fraction as Fr

import numpy as np
from scipy import optimize

import egr_rngvec as V

MUSTER = ("BC", "AD", "BD", "AC")          # Reihenfolge der Zählungen (und der Farbwerte 0 bis 3 in der Heatmap)
KAPAZITAET = (-100, 190, 200)             # -100 und 200 aus dem ausgedachten Kapazitätsfall (G niedrig / hoch), 190 ist der ausgedachte Mietvertrag mit Festpreis
KT = (0, 2400, 2500)
TOL = 1e-12                                # Gleichstand bei Gleitkomma-Nutzen


def struktur(a_pct: int, b_pct: int):
    """(a, b, c) als Brüche aus ganzen Prozentwerten; c = 1 - a - b muss mindestens 0 sein."""
    a, b = Fr(a_pct, 100), Fr(b_pct, 100)
    c = 1 - a - b
    if a < 0 or b < 0 or c < 0:
        raise ValueError("a, b, c müssen nichtnegativ sein und sich zu 1 addieren")
    return a, b, c


def lotterien(x, a, b, c, q=None):
    """(A, B, C, D); mit q wird D zu (x1: q, x0: 1 - q) (die gemeinsame Konsequenz stimmt dann nur bei q = 1 - c)."""
    x0, x1, x2 = x
    dq = 1 - c if q is None else q
    return (
        [(x2, a), (x1, c), (x0, b)],
        [(x1, Fr(1))],
        [(x2, a), (x0, b + c)],
        [(x1, dq), (x0, 1 - dq)],
    )


def eu(lot, u):
    """Erwartungsnutzen einer Lotterie (Liste von Paaren) bei Nutzen u (Funktion)."""
    return sum(p * u(x) for x, p in lot)


def zeilen(a, b, c, q=None):
    """Zeilen (B > A) und (C > D) in den Koeffizienten von (u0, u1, u2). Mit q = 1 - c (Standard) addieren sie sich zum Nullvektor."""
    zb = (-b, 1 - c, -a)
    dq = 1 - c if q is None else q
    zc = (b + c - (1 - dq), -dq, a)
    return zb, zc


def zeilensumme(zb, zc):
    return tuple(p + q for p, q in zip(zb, zc))


def muster_aus_u(x, a, b, c, u, q=None, tol=0):
    """Muster der Wahlen bei Nutzen u: 'B'/'A' in Frage 1, 'C'/'D' in Frage 2; '=' bei Gleichstand (|Differenz| <= tol)."""
    A, B, C, D = lotterien(x, a, b, c, q)
    d1 = eu(B, u) - eu(A, u)
    d2 = eu(C, u) - eu(D, u)
    w1 = "B" if d1 > tol else ("A" if d1 < -tol else "=")
    w2 = "C" if d2 > tol else ("D" if d2 < -tol else "=")
    return w1 + w2


def t_schwelle(a, b):
    """Frage 1 kippt (B > A) bei t > a / (a + b); None, wenn a + b = 0 (dann sind A und B dieselbe Lotterie)."""
    return None if a + b == 0 else a / (a + b)


def fenster(a, b, c, q=None):
    """Fenster der Nutzenwerte t, die (B, C) erklären: (a/(a+b), min(1, a/q)); Länge 0, wenn es leer ist. Rückgabe (unten, oben, Länge) als Brüche."""
    dq = 1 - c if q is None else q
    lo = t_schwelle(a, b)
    if lo is None or dq == 0:
        return Fr(0), Fr(0), Fr(0)
    hi = min(Fr(1), a / dq)
    return lo, hi, max(Fr(0), hi - lo)


def lp_spielraum(zb, zc):
    """Größtes eps mit zb . u >= eps und zc . u >= eps bei 0 <= u0 <= u1 <= u2 <= 1 (Monotoniezeilen; ohne sie findet das LP bei verletzter Struktur Scheinlösungen)."""
    cvec = [0, 0, 0, -1]
    a_ub = [[-float(zb[0]), -float(zb[1]), -float(zb[2]), 1], [-float(zc[0]), -float(zc[1]), -float(zc[2]), 1], [1, -1, 0, 0], [0, 1, -1, 0]]
    res = optimize.linprog(cvec, A_ub=a_ub, b_ub=[0, 0, 0, 0], bounds=[(0, 1)] * 3 + [(None, 1)], method="highs")
    return float(-res.fun)


# --- Nutzenfamilien ---------------------------------------------------------------------------------------------------------------------------

def t_cara(x, rho):
    """Normierter mittlerer Nutzenwert t = (u(x1) - u(x0)) / (u(x2) - u(x0)) bei u(v) = -exp(-v / rho) (konstante absolute Risikoaversion, Sicherheitsäquivalent-Kürzel CARA)."""
    rho = np.asarray(rho, dtype=float)
    return np.expm1(-(x[1] - x[0]) / rho) / np.expm1(-(x[2] - x[0]) / rho)


def vermoegen_standard(x0):
    """Anfangsvermögen der Potenzfamilie: 1 GE, wenn alle Ergebnisse nichtnegativ sind (K/T-Beträge), sonst so viel, dass das schlechteste Ergebnis 50 GE Vermögen lässt (150 bei x0 = -100)."""
    return 1.0 if x0 >= 0 else 50.0 - x0


def t_potenz(x, gamma, w0):
    """t bei u(v) = (w0 + v)^(1 - gamma) / (1 - gamma) (gamma = 1: Logarithmus); verlangt w0 + x0 > 0."""
    gamma = np.asarray(gamma, dtype=float)
    w = [w0 + v for v in x]
    if np.any(np.asarray(w) <= 0):
        raise ValueError("w0 + x0 muss positiv sein")
    log = np.abs(gamma - 1.0) < 1e-9
    e = np.where(log, 1.0, 1.0 - gamma)               # Nenner nicht 0; der Zweig log wird unten ersetzt
    p0, p1, p2 = (np.power(float(wi), e) for wi in w)
    t = (p1 - p0) / (p2 - p0)
    t_log = (math.log(w[1]) - math.log(w[0])) / (math.log(w[2]) - math.log(w[0]))
    return np.where(log, t_log, t)


def diffs_aus_t(zb, zc, t):
    """EU-Differenzen beider Fragen bei u = (0, t, 1): zb . u und zc . u (Gleitkomma)."""
    t = np.asarray(t, dtype=float)
    return float(zb[1]) * t + float(zb[2]), float(zc[1]) * t + float(zc[2])


def klassiere(d1, d2, tol=TOL):
    """Zählt die Muster aus den Differenzen (Felder): {'BC': .., 'AD': .., 'BD': .., 'AC': .., 'Gleichstand': ..}; Gleichstand heißt: eine der beiden Differenzen ist höchstens tol."""
    d1, d2 = np.asarray(d1), np.asarray(d2)
    gleich = (np.abs(d1) <= tol) | (np.abs(d2) <= tol)
    b, c = d1 > tol, d2 > tol
    zaehler = {
        "BC": int(np.sum(~gleich & b & c)), "AD": int(np.sum(~gleich & ~b & ~c)), "BD": int(np.sum(~gleich & b & ~c)),
        "AC": int(np.sum(~gleich & ~b & c)), "Gleichstand": int(np.sum(gleich)),
    }
    return zaehler


RHO_GITTER = np.logspace(math.log10(5), 7, 1000)                      # 1000 Werte von 5 bis 1e7, logarithmisch
GAMMA_GITTER = np.concatenate([np.linspace(0.05, 0.98, 200), np.linspace(1.02, 12, 200)])   # 400 Werte; gamma = 1 ausgelassen (dort ist u logarithmisch)


def familien_zaehlung(x, a, b, c, w0=None):
    """Muster über 1000 Exponential- und 400 Potenzfunktionen: (Zählung, Anzahl der Funktionen)."""
    zb, zc = zeilen(a, b, c)
    w0 = vermoegen_standard(x[0]) if w0 is None else w0
    t = np.concatenate([t_cara(x, RHO_GITTER), t_potenz(x, GAMMA_GITTER, w0)])
    d1, d2 = diffs_aus_t(zb, zc, t)
    return klassiere(d1, d2), int(t.size)


def eu_ueber_rho(x, a, b, c, rhos):
    """Beide EU-Differenzen (B - A und C - D) bei CARA-Nutzen, normiert auf u(x0) = 0, u(x2) = 1, über das Feld rhos."""
    zb, zc = zeilen(a, b, c)
    return diffs_aus_t(zb, zc, t_cara(x, rhos))


def rho_a(x, a, b):
    """ρ_A: das ρ, bei dem t(ρ) gleich der Schwelle t* ist, beide Fragen kippen dort zugleich; None, wenn es für ρ > 0 keins gibt (t* nicht zwischen x-Verhältnis und 1)."""
    ts = t_schwelle(a, b)
    if ts is None or x[2] == x[0]:
        return None
    ts = float(ts)
    lo, hi = (x[2] - x[0]) / 700.0, 1e9

    def f(r):
        return float(t_cara(x, r)) - ts

    if not (f(lo) > 0 > f(hi)):
        return None
    return float(optimize.brentq(f, lo, hi, xtol=1e-12, rtol=1e-14))


def zufallsvektoren(seed, n, a, b, c):
    """Muster bei n Nutzenvektoren: (1) normiert u0 = 0, u2 = 1, t gleichverteilt; (2) unnormiert (u0, u1, u2) gleichverteilt in [0, 1]^3.
    Beide aus dem ganzzahligen SplitMix64-Strom (Zufalls-Seed; die zweite Folge aus seed + 1)."""
    zb, zc = zeilen(a, b, c)
    t = V.uniform_array(seed, n)
    d1, d2 = diffs_aus_t(zb, zc, t)
    normiert = klassiere(d1, d2)
    u = V.uniform_array(seed + 1, 3 * n).reshape(n, 3)
    z1 = np.array([float(v) for v in zb])
    z2 = np.array([float(v) for v in zc])
    unnormiert = klassiere(u @ z1, u @ z2)
    return normiert, unnormiert


# --- CVaR der Gewinne (Nachbar cvar-demo rechnet Kosten; hier Gewinne, das Vorzeichen ist gedreht) ------------------------------------------------

def cvar_gewinn(lot, eps):
    """Mittel der schlechtesten eps-Wahrscheinlichkeitsmasse einer Gewinn-Lotterie (Liste von Paaren), in Brüchen."""
    eps = Fr(eps)
    rest, summe = eps, Fr(0)
    for xv, p in sorted(lot, key=lambda xp: xp[0]):
        nehm = min(p, rest)
        summe += nehm * xv
        rest -= nehm
        if rest <= 0:
            break
    return summe / eps


def cvar_zaehlung(x, a, b, c, n=1000):
    """Muster bei CVaR zum Niveau eps = k/n, k = 1..n, in Brüchen: {'BC','AD','BD','AC','Gleichstand'} (Gleichstand: eine Frage ohne Unterschied)."""
    A, B, C, D = lotterien(x, a, b, c)
    z = {"BC": 0, "AD": 0, "BD": 0, "AC": 0, "Gleichstand": 0}
    for k in range(1, n + 1):
        e = Fr(k, n)
        d1 = cvar_gewinn(B, e) - cvar_gewinn(A, e)
        d2 = cvar_gewinn(C, e) - cvar_gewinn(D, e)
        if d1 == 0 or d2 == 0:
            z["Gleichstand"] += 1
        else:
            z[("B" if d1 > 0 else "A") + ("C" if d2 > 0 else "D")] += 1
    return z

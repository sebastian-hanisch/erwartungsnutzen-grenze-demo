"""Antwortrauschen: was das Zählen von Wahlmustern beweist.

Modell (eigene Annahme dieser Demo, nicht aus einer Quelle): Eine Befragte hat einen Nutzenvektor mit d = EU(B) - EU(A) = -(EU(C) - EU(D)) (die beiden Zeilen sind gespiegelt).
Sie wählt B, wenn d + e1 > 0, und C, wenn -d + e2 > 0; e1, e2 sind Antwortfehler mit Median 0.
Herleitung der Randsumme (hier, kein Quellenbefund): für d > 0 gilt P(B) <= 1 und P(C) = P(e2 > d) <= 1/2, für d < 0 spiegelbildlich, für d = 0 sind beide 1/2;
also gilt je Person P(B) + P(C) <= 3/2, und nach Mittelung über eine Population mit gleichem Rauschen ebenso. Bei gleichem symmetrischem Rauschen in beiden Fragen ist die Summe genau 1.

Die Beispielwerte „82 % wählen B, 83 % wählen C, je N = 72“ (Kahneman/Tversky 1979, Problem 1 und 2) stammen aus einem Quellenbericht und sind im Original NICHT geprüft
(der Scan ließ sich hier nicht lesen); sie dienen nur als Größenordnung für die Randsumme."""

import math
from fractions import Fraction as Fr

import numpy as np
from scipy import stats
from scipy.special import ndtr, ndtri

import egr_rngvec as V

SCHRANKE = Fr(3, 2)
KT_N = 72
KT_PROZENT_B, KT_PROZENT_C = 82, 83                    # Prozentwerte laut Quellenbericht (nicht im Original geprüft)
KT_B = round(KT_PROZENT_B * KT_N / 100)                 # 59 Personen (0,82 * 72 = 59,04)
KT_C = round(KT_PROZENT_C * KT_N / 100)                 # 60 Personen (0,83 * 72 = 59,76)
KT_SUMME = Fr(KT_B + KT_C, KT_N)                        # 119/72
N_POPULATION = 1001                                      # Stützstellen der Population für die Randhäufigkeiten (Quantile einer Normalverteilung)


def d_aus_t(zb, t):
    """d = EU(B) - EU(A) bei u = (0, t, 1): die Zeile zb in (u0, u1, u2) auf den Nutzenvektor angewendet."""
    return float(zb[1]) * np.asarray(t, dtype=float) + float(zb[2])


def population_t(t_mittel, t_streuung, m=N_POPULATION):
    """Feste Stützstellen der Population (Quantile (i + 1/2)/m einer Normalverteilung um t_mittel), auf [0, 1] begrenzt: kein Zufall, die Randhäufigkeiten sind Mittelwerte darüber."""
    z = ndtri((np.arange(m) + 0.5) / m)
    return np.clip(t_mittel + t_streuung * z, 0.0, 1.0)


def randhaeufigkeiten(zb, t_mittel, t_streuung, s1, s2):
    """Erwartete Anteile P(B), P(C) und ihre Summe in der Population bei normalverteilten Fehlern der Streuung s1 (Frage 1) und s2 (Frage 2), s1, s2 > 0."""
    d = d_aus_t(zb, population_t(t_mittel, t_streuung))
    p_b = float(np.mean(ndtr(d / s1)))
    p_c = float(np.mean(ndtr(-d / s2)))
    return p_b, p_c, p_b + p_c


def orthant(r):
    """P(e1 > 0, e2 > 0) bei Standardnormalfehlern mit Korrelation r: 1/4 + arcsin(r) / (2 pi); der größte Wert von P(B, C) über d bei gleichem Rauschen in beiden Fragen (Maximum bei d = 0)."""
    return 0.25 + math.asin(r) / (2 * math.pi)


def simuliere(seed, wiederholungen, n, zb, t_mittel, t_streuung, s1, s2, r):
    """Wiederholungen mal n Befragte, die beide Fragen beantworten; Fehler normalverteilt (Streuung s1, s2, Korrelation r).
    Je Befragte drei Normalzahlen aus dem plattformfesten SplitMix64-Strom: Nutzenwert t, Fehler e1 und der unabhängige Anteil von e2.
    Rückgabe: Felder der Länge `wiederholungen` mit (Zahl B, Zahl C, Zahl (B und C))."""
    z = V.normal_matrix(seed, wiederholungen * n, 3)
    t = np.clip(t_mittel + t_streuung * z[:, 0], 0.0, 1.0)
    d = d_aus_t(zb, t)
    e1 = s1 * z[:, 1]
    e2 = s2 * (r * z[:, 1] + math.sqrt(max(0.0, 1.0 - r * r)) * z[:, 2])
    b = (d + e1 > 0).reshape(wiederholungen, n)
    c = (-d + e2 > 0).reshape(wiederholungen, n)
    return b.sum(axis=1), c.sum(axis=1), (b & c).sum(axis=1)


def ueberschreitung_exakt(n, p, summe_min):
    """P(X1 + X2 >= summe_min) für zwei unabhängige Binomialzahlen mit n Versuchen und Erfolgswahrscheinlichkeit p (Bruch), exakt in Brüchen."""
    p = Fr(p)
    pm = [math.comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(n + 1)]
    rest = [Fr(0)] * (n + 2)                              # rest[j] = P(X >= j)
    for j in range(n, -1, -1):
        rest[j] = rest[j + 1] + pm[j]
    gesamt = Fr(0)
    for i in range(n + 1):
        j = max(0, summe_min - i)
        gesamt += pm[i] * (rest[j] if j <= n else Fr(0))
    return gesamt


def groesste_ueberschreitung(n, summe_min, schritte=500):
    """Größte Wahrscheinlichkeit P(X1 + X2 >= summe_min) unter p1 + p2 = 3/2 (p1 von 0,5 bis 1, Gitter): (Wert, p1). Gleitkomma mit scipy.stats.binom."""
    k = np.arange(n + 1)
    best, best_p = 0.0, None
    for p1 in np.linspace(0.5, 1.0, schritte + 1):
        faltung = np.convolve(stats.binom.pmf(k, n, p1), stats.binom.pmf(k, n, 1.5 - p1))
        tail = float(faltung[summe_min:].sum())
        if tail > best:
            best, best_p = tail, float(p1)
    return best, best_p


def standardfehler_summe(n, x_b, x_c):
    """Näherung für unabhängige Gruppen: Standardfehler der Summe der beiden Anteile."""
    p1, p2 = x_b / n, x_c / n
    return math.sqrt(p1 * (1 - p1) / n + p2 * (1 - p2) / n)

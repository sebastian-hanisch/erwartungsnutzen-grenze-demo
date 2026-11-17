"""Ellsberg-Urne und Prior-Mengen in Brüchen: eine Wahrscheinlichkeit reicht nicht, Maxmin und α-Maxmin erklären das Wahlmuster.

Urne (Ellsberg 1961, S. 653 bis 654; die Beschreibung stammt aus einem Quellenbericht über einen Scan, das Original ist hier nicht selbst geöffnet): 30 rote Kugeln, 60 schwarze oder gelbe Kugeln in unbekanntem Verhältnis; p_B = Anteil schwarz, 0 <= p_B <= 2/3.
Wetten (Gewinn W bei Treffer): A = rot, B = schwarz, C = rot oder gelb, D = schwarz oder gelb. Bekanntes Muster nach Ellsberg (laut Quellenbericht, Häufigkeit nicht belegt): A vor B und D vor C.
Gewinnwahrscheinlichkeit: A = 1/3, B = p_B, C = 1 - p_B, D = 2/3.

Kapazitätsfall mit Spanne (ausgedacht): G (+200 bei hoher, -100 bei niedriger Nachfrage) gegen K (sicher +30), P(hoch) = p nur als Intervall [l, u] bekannt.
Regeln für eine Menge von Priors: Maxmin (schlechtester Prior), α-Maxmin (Gewicht α auf den schlechtesten, 1 - α auf den besten Prior; α = 1 ist Maxmin, α = 0 Maxmax)."""

from fractions import Fraction as Fr

URNE_VOLL = (Fr(0), Fr(2, 3))             # Spanne von p_B ohne weitere Kenntnis
G_HOCH, G_NIEDRIG, K_SICHER = 200, -100, 30


def urne_werte(p_b, w=1):
    """Gewinnwahrscheinlichkeit mal W der vier Wetten bei einem Prior p_B: {'A','B','C','D'}."""
    return {"A": Fr(w) * Fr(1, 3), "B": Fr(w) * p_b, "C": Fr(w) * (1 - p_b), "D": Fr(w) * Fr(2, 3)}


def prior_zeilen(p_b):
    """Zeilen (A > B) und (D > C) bei einem Prior: 1/3 - p_B und p_B - 1/3 (Summe 0 für jeden Prior)."""
    v = urne_werte(p_b)
    return v["A"] - v["B"], v["D"] - v["C"]


def prior_zaehlung(nenner=3000, kmax=2000):
    """Raster p_B = k/nenner, k = 0..kmax (2001 Priors): beide Wahlen / nur A vor B / nur D vor C / beide gleichwertig."""
    z = {"beide": 0, "nur_AB": 0, "nur_DC": 0, "gleich": 0, "n": kmax + 1}
    for k in range(kmax + 1):
        ab, dc = prior_zeilen(Fr(k, nenner))
        if ab > 0 and dc > 0:
            z["beide"] += 1
        elif ab > 0:
            z["nur_AB"] += 1
        elif dc > 0:
            z["nur_DC"] += 1
        else:
            z["gleich"] += 1
    return z


def hurwicz(alpha, werte):
    """α-Maxmin-Wert: α mal das Minimum plus (1 - α) mal das Maximum der Werte über die Prior-Menge."""
    alpha = Fr(alpha)
    return alpha * min(werte) + (1 - alpha) * max(werte)


def urne_regelwerte(l, u, alpha, w=1):
    """Werte der vier Wetten bei α-Maxmin über p_B in [l, u] (alle Werte linear in p_B, die Extrema liegen an den Rändern); alpha = 1 ist Maxmin."""
    w = Fr(w)
    l, u = Fr(l), Fr(u)
    return {
        "A": hurwicz(alpha, [w / 3]),
        "B": hurwicz(alpha, [w * l, w * u]),
        "C": hurwicz(alpha, [w * (1 - l), w * (1 - u)]),
        "D": hurwicz(alpha, [w * Fr(2, 3)]),
    }


def urne_wahlen(l, u, alpha, w=1):
    """(A vor B, D vor C) als Wahrheitswerte (strikt) und die Werte."""
    v = urne_regelwerte(l, u, alpha, w)
    return v["A"] > v["B"], v["D"] > v["C"], v


def intervall_zaehlung(nenner=90, kmax=60):
    """Maxmin über Intervalle [k/nenner, m/nenner], 0 <= k <= m <= kmax: Zahl der Intervalle, die beide Wahlen erklären, und alle Intervalle."""
    erklaert = alle = 0
    for k in range(kmax + 1):
        for m in range(k, kmax + 1):
            a_b, d_c, _ = urne_wahlen(Fr(k, nenner), Fr(m, nenner), 1)
            alle += 1
            erklaert += a_b and d_c
    return erklaert, alle


def alpha_zaehlung(nenner=100):
    """α = k/100, k = 0..100 beim vollen Intervall [0, 2/3]: die k, für die α-Maxmin beide Wahlen erklärt."""
    ks = []
    for k in range(nenner + 1):
        a_b, d_c, _ = urne_wahlen(*URNE_VOLL, Fr(k, nenner))
        if a_b and d_c:
            ks.append(k)
    return ks


# --- Kapazitätsfall mit Spanne --------------------------------------------------------------------------------------------------------------

def p_schwelle(g_hoch=G_HOCH, g_niedrig=G_NIEDRIG, k=K_SICHER):
    """Ein Prior p wählt G genau bei p > (K - g_niedrig) / (g_hoch - g_niedrig) (13/30 im Kapazitätsfall)."""
    return Fr(k - g_niedrig, g_hoch - g_niedrig)


def ew_g(p, g_hoch=G_HOCH, g_niedrig=G_NIEDRIG):
    return Fr(g_hoch) * p + Fr(g_niedrig) * (1 - p)


def kap_wahl(l, u, alpha, k=K_SICHER):
    """α-Maxmin über P(hoch) in [l, u]: wählt G, wenn der α-Wert des Erwartungswerts von G über K liegt. Rückgabe (G gewählt?, Wert von G)."""
    wert = hurwicz(alpha, [ew_g(Fr(l)), ew_g(Fr(u))])
    return wert > k, wert


def kap_intervall_zaehlung(nenner=60):
    """Maxmin über Intervalle [k/60, m/60], k <= m: (Intervalle insgesamt, davon mit G gewählt, davon mit l < p* < u, Übereinstimmung der Regel 'G genau bei l > p*')."""
    ps = p_schwelle()
    alle = g = innen = regel_ok = 0
    for k in range(nenner + 1):
        for m in range(k, nenner + 1):
            l, u = Fr(k, nenner), Fr(m, nenner)
            gewaehlt, _ = kap_wahl(l, u, 1)
            alle += 1
            g += gewaehlt
            innen += l < ps < u
            regel_ok += gewaehlt == (l > ps)
    return {"alle": alle, "G": g, "innen": innen, "regel_ok": regel_ok}

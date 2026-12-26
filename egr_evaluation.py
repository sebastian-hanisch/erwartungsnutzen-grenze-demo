"""Kennzahlen der fünf Experimente, Verdikte (reine Funktionen: Art und Text) und Formatierung.

Jedes Verdikt nennt die Zähleinheit (Vektoren, Funktionen, Nutzenwerte, Befragte, Parameterzellen, Priors, Intervalle) und die Voraussetzung (Struktur, Beträge, Modell)."""

from fractions import Fraction as Fr

import numpy as np

import egr_allais as X
import egr_ambiguity as AM
import egr_noise as N
import egr_rdu as R

S_ZELLEN = R.N_ZELLEN
GAMMA_ZEILE = R.GAMMA_GITTER[None, :]


# --- Formatierung -----------------------------------------------------------------------------------------------------------------------------

def de(x, nd=2):
    """Dezimalkomma statt Punkt."""
    return f"{x:.{nd}f}".replace(".", ",")


def pct(x, nd=1):
    """Anteil (0 bis 1) als Prozent mit Dezimalkomma."""
    return de(100.0 * x, nd) + " %"


def bruch(f):
    f = Fr(f)
    return str(f.numerator) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"


def ganzzahl(n):
    return f"{int(n):,}".replace(",", " ")


def muster_text(m):
    return "(" + ", ".join(m) + ")" if len(m) == 2 and "=" not in m else m


# --- Experiment 1: die drei Zeilen ------------------------------------------------------------------------------------------------------------

def betraege_gueltig(x0, x1, x2):
    return x0 <= x1 <= x2 and x0 < x2


def exp1(x, a_pct, b_pct, familie, rho, gamma, t_frei, nvec, seed):
    """Alles für Experiment 1 (Struktur, Zeilen, Zählungen). x = (x0, x1, x2)."""
    a, b, c = X.struktur(a_pct, b_pct)
    zb, zc = X.zeilen(a, b, c)
    ts = X.t_schwelle(a, b)
    lot = X.lotterien(x, a, b, c)
    ew = [sum(p * v for v, p in L) for L in lot]
    t_lin = Fr(x[1] - x[0], x[2] - x[0])
    w0 = X.vermoegen_standard(x[0])
    if familie == "Exponential (ρ)":
        t_gew = float(X.t_cara(x, rho))
    elif familie == "Potenz (γ)":
        t_gew = float(X.t_potenz(x, gamma, w0))
    else:
        t_gew = float(t_frei)
    d1, d2 = X.diffs_aus_t(zb, zc, t_gew)
    wahl = X.klassiere(np.array([d1]), np.array([d2]))
    muster_gew = next((m for m in X.MUSTER if wahl[m] == 1), "=")
    fam, n_fam = X.familien_zaehlung(x, a, b, c, w0)
    normiert, unnormiert = X.zufallsvektoren(seed, nvec, a, b, c)
    return {
        "a": a, "b": b, "c": c, "zb": zb, "zc": zc, "summe": X.zeilensumme(zb, zc), "tstar": ts, "ew": ew, "t_lin": t_lin, "w0": w0,
        "muster_ew": X.muster_aus_u(x, a, b, c, lambda v: Fr(v)),
        "rho_a": X.rho_a(x, a, b), "t_gew": t_gew, "d1": float(d1), "muster_gew": muster_gew, "gew_gleich": wahl["Gleichstand"] == 1,
        "fam": fam, "n_fam": n_fam, "normiert": normiert, "unnormiert": unnormiert, "nvec": nvec,
        "lp": X.lp_spielraum(zb, zc), "t_inf": t_lin,
    }


def verdict_exp1(r, x):
    """Kernaussage von Experiment 1 aus den Zählungen; gilt nur für diese Struktur und diese drei Ergebnisse."""
    leer_n = r["normiert"]["BC"] == 0 and r["normiert"]["AD"] == 0 and r["unnormiert"]["BC"] == 0 and r["unnormiert"]["AD"] == 0
    leer_f = r["fam"]["BC"] == 0 and r["fam"]["AD"] == 0
    summe_null = all(v == 0 for v in r["summe"])
    if r["tstar"] is None:
        return "warning", "Mit a = 0 und b = 0 sind A und B dieselbe Lotterie: es gibt nichts zu wählen."
    kopf = (f"Zeilensumme {'0' if summe_null else 'nicht 0'} in Brüchen: "
            + ("als Erwartungsnutzen erklärt kein Nutzenvektor (B, C) oder (A, D)" if summe_null else "die Struktur hat keine gemeinsame Konsequenz im Sinne dieser Zeilen"))
    zaehl = (f"; (B, C) und (A, D) kommen in {ganzzahl(r['normiert']['BC'] + r['normiert']['AD'])} von {ganzzahl(r['nvec'])} normierten Vektoren, in "
             f"{ganzzahl(r['unnormiert']['BC'] + r['unnormiert']['AD'])} von {ganzzahl(r['nvec'])} unnormierten Vektoren und in {r['fam']['BC'] + r['fam']['AD']} von {r['n_fam']} "
             "Funktionen (Exponential und Potenz) vor")
    kipp = f". Beide Fragen kippen bei demselben Nutzenwert t* = {bruch(r['tstar'])} (≈ {de(float(r['tstar']), 4)})"
    if r["rho_a"] is not None:
        kipp += f", bei Exponentialnutzen bei ρ_A = {de(r['rho_a'], 1)} GE (darüber (A, C), darunter (B, D))"
    kipp += ". "
    schluss = ("Das gilt für diese Struktur und drei Ergebnisse und nur für den Erwartungsnutzen (Wahrscheinlichkeiten unverändert als Gewichte; eine Gewichtungsfunktion, Experiment 4, verzerrt sie); "
               "über die Häufigkeit des Musters bei Menschen sagt es nichts.")
    art = "success" if (summe_null and leer_n and leer_f) else "warning"
    return art, kopf + zaehl + kipp + schluss


# --- Experiment 2: die Messerschneide ---------------------------------------------------------------------------------------------------------

def exp2(x, a_pct, b_pct, q_pct, t):
    """Fenster der Nutzenwerte, die (B, C) erklären, für D mit q statt 1 - c als Wahrscheinlichkeit von x1."""
    a, b, c = X.struktur(a_pct, b_pct)
    q = Fr(round(q_pct * 10), 1000)
    lo, hi, laenge = X.fenster(a, b, c, q)
    zb, zc = X.zeilen(a, b, c, q)
    eps = X.lp_spielraum(zb, zc)
    tt = Fr(round(t * 1000), 1000)
    u = {x[0]: Fr(0), x[1]: tt, x[2]: Fr(1)}
    if x[1] in (x[0], x[2]):
        u = None                                           # keine echten drei Ergebnisse: u(x1) steht fest
    lot = X.lotterien(x, a, b, c, q)
    werte = None if u is None else [float(sum(p * u[v] for v, p in L)) for L in lot]
    muster = None if u is None else X.muster_aus_u(x, a, b, c, lambda v: u[v], q, tol=0)
    return {"a": a, "b": b, "c": c, "q": q, "lo": lo, "hi": hi, "laenge": laenge, "eps": eps, "t": tt, "werte": werte, "muster": muster, "exakt": 1 - c}


def fenster_ueber_q(a_pct, b_pct, qs_pct):
    a, b, c = X.struktur(a_pct, b_pct)
    return [float(X.fenster(a, b, c, Fr(round(q * 10), 1000))[2]) for q in qs_pct]


def nichtneg(x):
    """Gleitkommawert mit Untergrenze 0 und ohne negatives Null (keine Anzeige „-0,0000“)."""
    return max(x, 0.0) + 0.0


def q_text(q):
    return prozent_text(q) + " %"


def verdict_exp2(r):
    q_exakt = r["exakt"]
    ende = "Der Satz gilt nur für q ≥ 1 − c, nach unten auf den Prozentpunkt genau; ob Befragte die Zahlen so genau lesen, ist nicht gemessen."
    if r["laenge"] == 0:
        return "success", (f"q = {q_text(r['q'])}: kein Fenster, kein Nutzenwert erklärt (B, C) (LP-Spielraum {de(nichtneg(r['eps']), 4)}). "
                           f"Bei q ≥ 1 − c = {q_text(q_exakt)} ist das Fenster leer. " + ende)
    return "warning", (f"q = {q_text(r['q'])} liegt unter 1 − c = {q_text(q_exakt)}: ein Fenster von {pct(float(r['laenge']), 2)} der normierten Nutzenwerte (Zähleinheit: Nutzenwerte t in [0, 1]) "
                       f"erklärt (B, C), LP-Spielraum {de(r['eps'], 4)}. Bei dieser Abweichung ist „kein Nutzenvektor erklärt (B, C)“ falsch. " + ende)


# --- Experiment 3: Antwortrauschen ------------------------------------------------------------------------------------------------------------

def exp3(seed, a_pct, b_pct, tmean, tsd, s, ratio, r, n, wiederholungen=1000):
    a, b, c = X.struktur(a_pct, b_pct)
    zb, _ = X.zeilen(a, b, c)
    s2 = s * ratio
    p_b, p_c, summe = N.randhaeufigkeiten(zb, tmean, tsd, s, s2)
    xb, xc, xbc = N.simuliere(seed + 3, wiederholungen, n, zb, tmean, tsd, s, s2, r)
    summen = (xb + xc) / n
    return {
        "p_b": p_b, "p_c": p_c, "summe": summe, "sim_b": float(xb.mean() / n), "sim_c": float(xc.mean() / n), "sim_bc": float(xbc.mean() / n), "summen": summen,
        "ueber_kt": int(np.sum(summen >= float(N.KT_SUMME) - 1e-12)), "wiederholungen": wiederholungen, "n": n, "r": r, "gleich": ratio == 1.0,
        "orthant": N.orthant(r), "se": N.standardfehler_summe(N.KT_N, N.KT_B, N.KT_C),
    }


def verdict_exp3(r):
    kt = float(N.KT_SUMME)
    abstand = (kt - 1.5) / r["se"]
    if r["gleich"]:
        modell = f"Gleiches symmetrisches Rauschen in beiden Fragen: die Randsumme P(B) + P(C) ist {de(r['summe'], 4)} (genau 1)."
    else:
        modell = f"Ungleiches Rauschen: die Randsumme P(B) + P(C) ist {de(r['summe'], 3)}; mit Median-Null-Rauschen und gleicher Population ist 3/2 die Obergrenze."
    bc = f" Gemeinsam (B, C): {pct(r['sim_bc'], 1)} der simulierten Befragten" + (f" (Orthantformel bei gleichem Rauschen: höchstens {pct(r['orthant'], 1)})." if r["gleich"] else ".")
    vergleich = (f" Angenommene Beispielwerte zum Vergleich: 82 % und 83 % bei je N = 72, Summe 119/72 = {de(kt, 3)}, "
                 f"{de(abstand, 1)} Standardfehler über 3/2 (Näherung unter der Annahme zweier unabhängiger Stichproben; bei denselben Personen sind die Anteile nicht unabhängig). "
                 f"In {r['ueber_kt']} von {ganzzahl(r['wiederholungen'])} Wiederholungen mit je {r['n']} simulierten Befragten erreicht die Summe diesen Wert. "
                 f"Antworten dieselben 72 Personen beide Fragen, zeigen mindestens {bruch(N.KT_SUMME - 1)} = {pct(float(N.KT_SUMME - 1), 1)} von ihnen das Muster (B, C) (P(B) + P(C) − 1).")
    schluss = " Muster zählen beweist erst etwas, wenn das Rauschen modelliert ist (Zähleinheit: simulierte Befragte; keine Messung an Menschen)."
    return "info", modell + bc + vergleich + schluss


# --- Experiment 4: Gewichtungsfunktion ----------------------------------------------------------------------------------------------------------

def _gamma_bereich(code, muster):
    """Kleinstes und größtes γ der Zellen mit diesem Muster (Code 0 = (B, C), 1 = (A, D)); None, wenn es keine solche Zelle gibt."""
    gam = np.broadcast_to(GAMMA_ZEILE, code.shape)[code == muster]
    return (float(gam.min()), float(gam.max())) if gam.size else None


def exp4(x, a_pct, b_pct, alpha, gamma, paar):
    code, gleich = R.muster_gitter(x, a_pct, b_pct)
    zaehl = R.zaehlung(code)
    m, werte = R.muster_ein_punkt(x, a_pct, b_pct, alpha, gamma)
    s3, r4 = R.problem34_gitter()
    zweites_sr = int(np.sum(s3 & r4))
    zweites_in_bc = int(np.sum(s3 & r4 & (code == 0)))
    ein_s3, ein_r4 = R.problem34_ein_punkt(alpha, gamma)
    w34 = tuple(float(R.rdu_hundertstel(L, 0, alpha, gamma)) for L in (R.P3_SICHER, R.P3_RISKANT, R.P4_RISKANT, R.P4_NAHEZU_SICHER))
    return {"g_bc": _gamma_bereich(code, 0), "g_ad": _gamma_bereich(code, 1), "w34": w34, "code": code, "gleich": gleich, "zaehl": zaehl, "muster": m, "werte": werte, "sr": zweites_sr, "sr_in_bc": zweites_in_bc, "s3": ein_s3, "r4": ein_r4, "paar": paar, "x": x}


def verdict_exp4(r):
    z = r["zaehl"]
    teil1 = (f"Die Gewichtungsfunktion erklärt (B, C) in {z['BC']} von {S_ZELLEN} Parameterzellen, aber das umgekehrte Muster (A, D) in {z['AD']} (Zähleinheit: Zellen γ × α; "
             "ihr Inhalt liegt im Vorzeichen von γ − 1, nicht im Muster). ")
    bc, ad = r.get("g_bc"), r.get("g_ad")
    if bc and ad:
        zusatz = "das ist die entgegengesetzte Verzerrung (γ < 1 gegen γ > 1)" if bc[1] < 1 < ad[0] else ("die Bereiche sind getrennt" if bc[1] < ad[0] else "die Bereiche überlappen")
        teil1 += f"(B, C) kommt bei γ von {de(bc[0], 2)} bis {de(bc[1], 2)} vor, (A, D) bei γ von {de(ad[0], 2)} bis {de(ad[1], 2)}: {zusatz}. "
    teil2 = (f"Das zweite Paar (Problem 3 und 4, „sicher, riskanter“) trifft in {r['sr']} Zellen zu, davon liegen {r['sr_in_bc']} in (B, C)-Zellen: dieselbe Familie, keine unabhängige Prüfung. ")
    teil3 = ("α = 0,88 und γ = 0,61 sind die Werte, die Tversky und Kahneman 1992 an ihre Daten anpassten (zitiert nach Brandstätter u. a. 2006), und stehen nur im Preset „Gewichtung (γ = 0,61)“; "
             "die Zählungen gelten für das Parametergitter (γ 0,30 bis 1,50, α 0,50 bis 1,20), nicht für diese beiden Werte; ohne Referenzpunkt und ohne Verlustaversion.")
    return "info", teil1 + teil2 + teil3


# --- Experiment 5: Ellsberg -------------------------------------------------------------------------------------------------------------------

def exp5_urne(k_pb, k_l, k_u, k_alpha, w):
    p_b = Fr(k_pb, 90)
    l, u = sorted((Fr(k_l, 90), Fr(k_u, 90)))
    ein_ab, ein_dc = (v > 0 for v in AM.prior_zeilen(p_b))
    einzel = AM.urne_werte(p_b, w)
    ab, dc, regel = AM.urne_wahlen(l, u, Fr(k_alpha, 100), w)
    mm_ab, mm_dc, _ = AM.urne_wahlen(l, u, 1, w)
    return {"p_b": p_b, "l": l, "u": u, "einzel": einzel, "ein_ab": ein_ab, "ein_dc": ein_dc, "regel": regel, "ab": ab, "dc": dc, "mm_ab": mm_ab, "mm_dc": mm_dc,
            "prior": AM.prior_zaehlung(), "intervalle": AM.intervall_zaehlung(), "alpha_ks": AM.alpha_zaehlung(), "alpha": Fr(k_alpha, 100), "w": w}


def exp5_kapazitaet(k_p, k_l, k_u, k_alpha):
    p = Fr(k_p, 60)
    l, u = sorted((Fr(k_l, 60), Fr(k_u, 60)))
    alpha = Fr(k_alpha, 100)
    g_ein = AM.ew_g(p) > AM.K_SICHER
    g_regel, wert = AM.kap_wahl(l, u, alpha)
    z = AM.kap_intervall_zaehlung()
    return {"p": p, "l": l, "u": u, "alpha": alpha, "g_ein": g_ein, "g_regel": g_regel, "wert": wert, "pstern": AM.p_schwelle(), "zaehl": z, "ew_p": AM.ew_g(p)}


def verdict_exp5_urne(r):
    p = r["prior"]
    teil1 = f"Kein einzelner Prior erklärt beide Wahlen: {p['beide']} von {ganzzahl(p['n'])} Priors p_B = k/3000 (Zähleinheit Priors; die Zeilen sind 1/3 − p_B und p_B − 1/3, Summe 0). "
    erkl, alle = r["intervalle"]
    teil2 = (f"Maxmin über ein Intervall [l, u] erklärt beide Wahlen genau bei l < 1/3 < u ({erkl} von {ganzzahl(alle)} Intervallen im Raster k/90); "
             f"α-Maxmin über [0, 2/3] genau für α > 1/2 ({len(r['alpha_ks'])} von 101 Werten k/100). ")
    teil3 = ("Das beweist nicht, dass Menschen Maxmin folgen: Liegt die bekannte Vergleichswahrscheinlichkeit im Intervall, sagt Maxmin nie eine Vorliebe für die unbekannte voraus. "
             "In Experimenten von Kocher, Lahno und Trautmann (Diskussionspapier 2015) war in vier Fällen (reiner Gewinn und reiner Verlust, je kleine und mittlere Wahrscheinlichkeit) eine Mehrheit nahezu "
             "neutral; bei den deutlich Abweichenden überwog das Meiden der unbekannten Wette bei Gewinnen mit mittlerer und bei Verlusten mit kleiner Wahrscheinlichkeit, in den beiden anderen Fällen das Vorziehen.")
    return "info", teil1 + teil2 + teil3


def verdict_exp5_kap(r):
    z = r["zaehl"]
    teil1 = (f"Ein Prior wählt G genau bei p > 13/30 ≈ {de(13 / 30, 3)}. Maxmin über [l, u] wählt G genau bei l > 13/30 ({ganzzahl(z['regel_ok'])} von {ganzzahl(z['alle'])} Intervallen im Raster 1/60 bestätigen die Regel). ")
    teil2 = (f"In {z['innen']} von {ganzzahl(z['alle'])} Intervallen liegt 13/30 im Innern: Maxmin wählt K, obwohl ein Teil der Priors im Intervall G wählen würde (Zähleinheit Intervalle; ausgedachter Kapazitätsfall). ")
    teil3 = "Die Schwelle 13/30 gehört diesem Beispiel; sie ist keine Aussage über wirkliche Entscheidungen."
    return "info", teil1 + teil2 + teil3


def kap_gitter(k_alpha, nenner=60):
    """Code je (l, u) mit l <= u: 1 wenn G gewählt wird, sonst 0; None unterhalb der Diagonale."""
    alpha = Fr(k_alpha, 100)
    z = np.full((nenner + 1, nenner + 1), np.nan)
    for i in range(nenner + 1):
        for j in range(i, nenner + 1):
            z[j, i] = 1.0 if AM.kap_wahl(Fr(i, nenner), Fr(j, nenner), alpha)[0] else 0.0
    return z


def urne_gitter(k_alpha, w=1, nenner=90, kmax=60):
    """Code je (l, u) mit l <= u: 0 keine, 1 nur A vor B, 2 nur D vor C, 3 beide Wahlen erklärt."""
    alpha = Fr(k_alpha, 100)
    z = np.full((kmax + 1, kmax + 1), np.nan)
    for i in range(kmax + 1):
        for j in range(i, kmax + 1):
            ab, dc, _ = AM.urne_wahlen(Fr(i, nenner), Fr(j, nenner), alpha, w)
            z[j, i] = float(ab) + 2.0 * float(dc)
    return z


# --- Texte der Lotterien und Kernfragen -------------------------------------------------------------------------------------------------------

def ge_text(v):
    """Betrag mit Minuszeichen (−) statt Bindestrich."""
    return f"−{abs(v)}" if v < 0 else str(v)


def prozent_text(p):
    wert = f"{float(p) * 100:.1f}".rstrip("0").rstrip(".")
    return wert.replace(".", ",")


def lot_text(lot):
    """Lotterie als Text: Wahrscheinlichkeit in Prozent → Ergebnis (GE); Wahrscheinlichkeit 0 ausgelassen."""
    return ", ".join(f"{prozent_text(p)} % → {ge_text(v)}" for v, p in lot if p != 0)


def zeile_text(z):
    return "(" + "; ".join(bruch(v) for v in z) + ")"


def kernfrage_1(r):
    if r["tstar"] is None:
        return "warning", "Mit a = 0 und b = 0 sind A und B dieselbe Lotterie."
    nulle = r["normiert"]["BC"] + r["normiert"]["AD"] + r["unnormiert"]["BC"] + r["unnormiert"]["AD"] + r["fam"]["BC"] + r["fam"]["AD"]
    if all(v == 0 for v in r["summe"]) and nulle == 0:
        return "success", (f"Nein, für diese Struktur kein Erwartungsnutzen (kein Nutzenvektor, keine Nutzenfunktion bei unveränderten Wahrscheinlichkeiten): die beiden Zeilen addieren sich in Brüchen zu 0, "
                           f"(B, C) und (A, D) kommen in 0 von {ganzzahl(r['nvec'])} Vektoren und 0 von {r['n_fam']} Funktionen vor. Voraussetzung: drei Ergebnisse, gemeinsame Konsequenz (a + b + c = 1).")
    return "warning", "Die Zählung zeigt ein Muster (B, C) oder (A, D): das widerspricht der Zeilensumme 0, bitte die Eingaben prüfen."


def kernfrage_2(r2, r3):
    if r2["laenge"] == 0:
        teil1 = f"Bei q = {q_text(r2['q'])} (gemeinsame Konsequenz stimmt oder q größer) gibt es kein Fenster"
    else:
        teil1 = f"Schon bei q = {q_text(r2['q'])} öffnet sich ein Fenster von {pct(float(r2['laenge']), 2)} der normierten Nutzenwerte"
    teil2 = (f"; Antwortrauschen mit Median null erlaubt höchstens die Randsumme P(B) + P(C) = 3/2, bei gleichem, stetig verteiltem symmetrischem Rauschen genau 1 "
             f"(gerade eingestellt: {de(r3['summe'], 3)}).")
    return "info", teil1 + teil2


def kernfrage_3(r4):
    z = r4["zaehl"]
    return "info", (f"Das Gewichtungsmodell erklärt (B, C) in {z['BC']} von {S_ZELLEN} Parameterzellen, aber (A, D) in {z['AD']}: Erklären ist kein Prüfen. "
                    "Die Zählung gilt für diese Betragswahl, Gewichtung ohne Referenzpunkt und Verlustaversion.")

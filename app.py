"""Wo der Erwartungsnutzen endet - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Zwei bekannte Antwortmuster (Allais-Paradoxon, Ellsberg-Urne) und was ein Wahlmuster beweist: Zeilensumme in Brüchen, Messerschneide der Struktur, Antwortrauschen,
Gewichtungsfunktion als Gegenprobe, Prior-Mengen. Die Beträge der Kapazitätsvariante sind ausgedacht (Modell, kein Fall).

Lauffähig mit: streamlit run app.py
"""

import pandas as pd
import streamlit as st

import egr_allais as X
import egr_constants as C
import egr_evaluation as ev
from egr_layout import dunkles_design, kopf_css
from egr_presets import (
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    SETTING_SPECS,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)
from egr_visualization import (
    build_eu_rho,
    build_fenster,
    build_fenster_ueber_q,
    build_intervall_gitter,
    build_muster_balken,
    build_rand_balken,
    build_randsumme,
    build_rdu_heatmap,
)

st.set_page_config(page_title="Wo der Erwartungsnutzen endet – Sebastian Hanisch", layout="wide")


@st.cache_data(show_spinner=False)
def _e1(x, a, b, familie, rho, gamma, t, nvec, seed):
    return ev.exp1(x, a, b, familie, rho, gamma, t, nvec, seed)


@st.cache_data(show_spinner=False)
def _e2(x, a, b, q, t):
    return ev.exp2(x, a, b, q, t)


@st.cache_data(show_spinner=False)
def _e3(seed, a, b, tmean, tsd, s, ratio, r, n):
    return ev.exp3(seed, a, b, tmean, tsd, s, ratio, r, n)


@st.cache_data(show_spinner=False)
def _e4(x, a, b, alpha, gamma, paar):
    return ev.exp4(x, a, b, alpha, gamma, paar)


@st.cache_data(show_spinner=False)
def _e5u(kp, kl, ku, ka, w):
    return ev.exp5_urne(kp, kl, ku, ka, w)


@st.cache_data(show_spinner=False)
def _e5k(kp, kl, ku, ka):
    return ev.exp5_kapazitaet(kp, kl, ku, ka)


@st.cache_data(show_spinner=False)
def _cvar(x, a, b):
    a_, b_, c_ = X.struktur(a, b)
    return X.cvar_zaehlung(x, a_, b_, c_)


@st.cache_data(show_spinner=False)
def _urne_gitter(ka, w):
    return ev.urne_gitter(ka, w)


@st.cache_data(show_spinner=False)
def _kap_gitter(ka):
    return ev.kap_gitter(ka)


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in egr_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("⚖️ Wo der Erwartungsnutzen endet")
st.markdown(
    """
Wer unter Unsicherheit wählt, rechnet oft mit einem **Erwartungsnutzen**: eine Nutzenfunktion über Ergebnisse und eine einzige Wahrscheinlichkeitsverteilung. Diese Demo prüft, wo das für **zwei bekannte Antwortmuster** nicht mehr geht:
das **Allais-Paradoxon** (zwei Fragen mit gemeinsamer Konsequenz) und die **Ellsberg-Urne** (eine unbekannte Wahrscheinlichkeit). Die Unmöglichkeit ist eine **Rechnung in Brüchen**, keine Meinung; die Falle ist, aus dem Muster auf „Menschen irren“
oder „Erwartungsnutzen ist widerlegt“ zu schließen.

Das Beispiel ist ein **Modell**: die Beträge der Kapazitätsvariante (−100, 190 und 200 GE) sind **ausgedacht**, kein Fall. Zahlen über Menschen kommen nur als angenommene Beispielwerte vor und sind keine eigene Messung.
Weiter unten: der Abschnitt **🔬 Experimente**, **🚧 Wo die Annahmen enden** und der Expander **📐 Mathematische Formulierung**.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/erwartungsnutzen-grenze-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Stellen Sie sich zwei Entscheidungen vor, jede mit zwei Angeboten, die für jeden möglichen Ausgang einen Betrag und eine Wahrscheinlichkeit nennen. Wer in der ersten Frage das sichere Angebot nimmt und in der zweiten das mit dem höheren Betrag, antwortet auf eine Weise, die vernünftig klingt. Die Demo rechnet nach, dass dieses Antwortpaar zu **keiner** Bewertung passt, die jedem Betrag einen Nutzen gibt und diese Nutzen mit ihren Wahrscheinlichkeiten gewichtet (Erwartungsnutzen): Die beiden Ungleichungen heben sich auf. Das ist eine Rechnung in diesem Modell mit ausgedachten Beträgen. Sie sagt nicht, wie oft Menschen so antworten, und sie beweist nicht, dass Menschen irren. Die Demo zeigt außerdem, wie genau die Zahlen stimmen müssen, was Antwortfehler und verzerrte Wahrscheinlichkeiten erklären können und was bei unbekannter Wahrscheinlichkeit gilt.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/erwartungsnutzen-grenze-erklaert.html)
        """
    )
# erklaerseite:einfach:end

with st.expander("So funktioniert die Prüfung", expanded=True):
    st.markdown(
        """
1. **Vier Lotterien aus drei Ergebnissen.** Frage 1 wählt zwischen B (x1 sicher) und A (meist x1, mit Wahrscheinlichkeit a das höchste Ergebnis x2, mit Wahrscheinlichkeit b das niedrigste x0); Frage 2 zwischen C und D, die aus A und B entstehen, indem die gemeinsame Konsequenz „x1 mit Wahrscheinlichkeit c“ durch x0 ersetzt wird.
2. **Jede Wahl ist eine Ungleichung im Nutzenvektor (u0, u1, u2).** „B vor A“ und „C vor D“ addieren sich zu 0 > 0: als Erwartungsnutzen (eine Nutzenfunktion, die Wahrscheinlichkeiten unverändert als Gewichte) ist das Muster (B, C) für jede Nutzenfunktion unmöglich, ebenso (A, D).
3. **Was das nicht sagt.** Die Algebra steht auf einer Messerschneide (schon ein Prozentpunkt weniger Wahrscheinlichkeit für x1 in D, q = 33 % statt 34 %, öffnet ein Fenster; bei q ≥ 34 % gibt es keins), sie sagt nichts über die Häufigkeit des Musters, und ein Modell, das es „erklärt“, erklärt bei der entgegengesetzten Verzerrung oft auch das Gegenteil.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    st.markdown("**Zufall**")
    seed = st.number_input(
        "Zufalls-Seed", *bounds("seed_input"), key="seed_input", step=1,
        help="Zufalls-Seed der Zufallsvektoren (Experiment 1) und der simulierten Befragten (Experiment 3). Gleiche Eingabe, gleiche Zahlen, auf jeder Plattform.",
    )
    st.button("🎲 Neuen Zufalls-Seed ziehen", width="stretch", on_click=randomize_seed)
    st.caption("Die übrigen Regler stehen bei ihrem Experiment.")

SS = st.session_state

# --- Primäransicht: die vier Lotterien -------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Das Paar von Lotterien")
st.caption(
    "Drei Ergebnisse x0 ≤ x1 ≤ x2 in Geldeinheiten (GE), Wahrscheinlichkeiten a (höchstes Ergebnis), b (niedrigstes Ergebnis) und c = 100 % − a − b. "
    "Die Beträge der Kapazitätsvariante sind ausgedacht; die K/T-Beträge (0 / 2400 / 2500) mit 33 / 66 / 1 % sind die Beträge, mit denen Kahneman und Tversky 1979 diese Struktur zeigten (Problem 1 und 2, zitiert nach Folien von T. Sarver; eine Variante des Allais-Beispiels mit kleineren Beträgen)."
)
c1, c2, c3, c4, c5 = st.columns(5)
c1.number_input("x0 (GE, niedrigstes)", *bounds("e1_x0"), key="e1_x0", step=10, help="Niedrigstes Ergebnis in GE.")
c2.number_input("x1 (GE, mittleres, in B sicher)", *bounds("e1_x1"), key="e1_x1", step=10, help="Mittleres Ergebnis in GE.")
c3.number_input("x2 (GE, höchstes)", *bounds("e1_x2"), key="e1_x2", step=10, help="Höchstes Ergebnis in GE.")
c4.slider("a (%)", *bounds("e1_a"), key="e1_a", help="Wahrscheinlichkeit des höchsten Ergebnisses in A und C.")
c5.slider("b (%)", *bounds("e1_b"), key="e1_b", help="Wahrscheinlichkeit des niedrigsten Ergebnisses in A. Die gemeinsame Konsequenz c = 100 % − a − b.")

X0, X1, X2 = int(SS["e1_x0"]), int(SS["e1_x1"]), int(SS["e1_x2"])
A_PCT, B_PCT = int(SS["e1_a"]), int(SS["e1_b"])
if not ev.betraege_gueltig(X0, X1, X2):
    st.error("Die Beträge müssen x0 ≤ x1 ≤ x2 mit x0 < x2 erfüllen.")
    st.stop()
if A_PCT + B_PCT > 99:
    st.error("a + b darf höchstens 99 % sein (c ist die gemeinsame Konsequenz und mindestens 1 %).")
    st.stop()
XS = (X0, X1, X2)

sync_query_params({k: SS[k] for k in SETTING_SPECS})

a_, b_, c_ = X.struktur(A_PCT, B_PCT)
zb_, zc_ = X.zeilen(a_, b_, c_)
lots = X.lotterien(XS, a_, b_, c_)
ewk = [sum(p * v for v, p in L) for L in lots]
tabelle = pd.DataFrame(
    {
        "Lotterie": ["A", "B", "C", "D"],
        "Zusammensetzung (Wahrscheinlichkeit → Ergebnis in GE)": [ev.lot_text(L) for L in lots],
        "Erwartungswert (GE)": [ev.de(float(e), 2) for e in ewk],
        "Frage": ["1 (gegen B)", "1 (gegen A)", "2 (gegen D)", "2 (gegen C)"],
    }
)
st.dataframe(tabelle, hide_index=True, width="stretch")
r_ew = ev.muster_text(X.muster_aus_u(XS, a_, b_, c_, lambda v: v)) if ewk else ""
m1, m2, m3 = st.columns(3)
m1.metric("Zeile „B vor A“ in (u0; u1; u2)", ev.zeile_text(zb_))
m2.metric("Zeile „C vor D“ in (u0; u1; u2)", ev.zeile_text(zc_))
m3.metric("Summe beider Zeilen", ev.zeile_text(X.zeilensumme(zb_, zc_)))
st.caption(
    f"Bei linearem Nutzen (Erwartungswert, Brüche gerechnet) wählt man {r_ew}. Jede Zeile hat die Koeffizientensumme 0, darum ändert u → αu + β keine Wahl und die Normierung u0 = 0, u2 = 1, t = u1 ist zulässig."
)

# Alle Experimente rechnen mit den Reglerwerten aus dem Session State (die Regler stehen weiter unten bei ihrem Experiment).
e1 = _e1(XS, A_PCT, B_PCT, SS["e1_familie"], int(SS["e1_rho"]), float(SS["e1_gamma"]), float(SS["e1_t"]), int(SS["e1_nvec"]), int(SS["seed_input"]))
e2 = _e2(XS, A_PCT, B_PCT, float(SS["e2_q"]), float(SS["e2_t"]))
e3 = _e3(int(SS["seed_input"]), A_PCT, B_PCT, float(SS["e3_tmean"]), float(SS["e3_tsd"]), float(SS["e3_s"]), float(SS["e3_ratio"]), float(SS["e3_r"]), int(SS["e3_n"]))
e4 = _e4(XS, A_PCT, B_PCT, float(SS["e4_alpha"]), float(SS["e4_gamma"]), SS["e4_paar"])

st.markdown("---")

# --- Kernfragen -----------------------------------------------------------------------------------------------------------------------------

st.markdown("## ❓ Kernfragen")
st.markdown("**1. Gibt es eine Nutzenfunktion, die beide Wahlen erklärt?**")
kind, text = ev.kernfrage_1(e1)
getattr(st, kind)(text)
st.markdown("**2. Wie genau muss die Struktur stimmen, und reicht Antwortrauschen?**")
kind, text = ev.kernfrage_2(e2, e3)
getattr(st, kind)(text)
st.markdown("**3. Was erklärt ein Modell, und was prüft es?**")
kind, text = ev.kernfrage_3(e4)
getattr(st, kind)(text)

st.markdown("---")

# --- Experiment 1 ---------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 1: Drei Zeilen, ein Widerspruch")
st.caption(
    "Zähleinheit: Nutzenvektoren (Zufallsvektoren) und Nutzenfunktionen (1000 Exponential- plus 400 Potenzfunktionen). Die Nutzenfunktion unten wird einzeln ausgewertet; "
    "die Zählungen laufen immer über alle 1400 Funktionen und über die gewählte Zahl von Vektoren."
)
f1, f2, f3, f4 = st.columns([1.2, 1, 1, 1])
f1.radio("Nutzenfamilie der Einzelprüfung", C.E1_FAMILIEN, key="e1_familie", help="Welche Funktion die Einzelprüfung auswertet.")
exp_aktiv = SS["e1_familie"] == C.E1_FAMILIEN[0]
pot_aktiv = SS["e1_familie"] == C.E1_FAMILIEN[1]
frei_aktiv = SS["e1_familie"] == C.E1_FAMILIEN[2]
f2.select_slider("ρ (GE, Exponential)", C.E1_RHO, key="e1_rho", disabled=not exp_aktiv, help="Risikotoleranz bei u(v) = −exp(−v/ρ); gilt nur bei der Familie Exponential.")
f3.slider("γ (Potenz)", *bounds("e1_gamma"), key="e1_gamma", step=0.05, disabled=not pot_aktiv, help="Risikoaversion bei u(v) = (w + v)^(1 − γ)/(1 − γ) mit dem Vermögen w; gilt nur bei der Familie Potenz (γ = 1: Logarithmus).")
f4.slider("t (freier Wert)", *bounds("e1_t"), key="e1_t", step=0.001, disabled=not frei_aktiv, help="Nutzenwert u(x1) bei u(x0) = 0 und u(x2) = 1; gilt nur bei der Familie Freier Wert t.")
st.select_slider("Zahl der Zufallsvektoren", C.E1_NVEC, key="e1_nvec", help="Wie viele Nutzenvektoren die Zählung zieht (Zufalls-Seed in der Seitenleiste).")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Schwelle t*", f"{ev.bruch(e1['tstar'])} ≈ {ev.de(float(e1['tstar']), 4)}" if e1["tstar"] is not None else "–", help="Bei t > t* wählt Frage 1 B, bei t < t* Frage 2 C: beide kippen an derselben Stelle.")
k2.metric("ρ_A (Exponential)", f"{ev.de(e1['rho_a'], 1)} GE" if e1["rho_a"] is not None else "keins für ρ > 0", help="Das ρ, bei dem beide Fragen zugleich kippen: darüber (A, C), darunter (B, D).")
k3.metric("Gewählte Funktion: t", ev.de(e1["t_gew"], 4))
k4.metric("Gewählte Funktion: Muster", "Gleichstand" if e1["gew_gleich"] else ev.muster_text(e1["muster_gew"]))
g1, g2 = st.columns(2)
g1.plotly_chart(build_eu_rho(XS, e1["a"], e1["b"], e1["c"], e1["rho_a"]), width="stretch", key="chart_e1_rho")
g2.plotly_chart(build_muster_balken(e1["normiert"], e1["unnormiert"], e1["nvec"]), width="stretch", key="chart_e1_balken")
st.caption(
    "Links: beide EU-Differenzen bei Exponentialnutzen, genau gespiegelt (eine ist das Negative der anderen), mit einem Nulldurchgang bei ρ_A. "
    f"Rechts: Anteile der vier Muster bei {ev.ganzzahl(e1['nvec'])} Vektoren; (B, C) und (A, D) bleiben bei 0, die Anteile von (B, D) und (A, C) hängen an der Verteilung der Vektoren (hier 1/34 gegen 33/34 bei normierten, etwa 1/2 gegen 1/2 bei unnormierten)."
)
zaehl = pd.DataFrame(
    [
        {"Gezählt über": f"{ev.ganzzahl(e1['nvec'])} normierte Vektoren (t gleichverteilt)", **{f"({m[0]}, {m[1]})": ev.ganzzahl(e1["normiert"][m]) for m in X.MUSTER}, "Gleichstand": e1["normiert"]["Gleichstand"]},
        {"Gezählt über": f"{ev.ganzzahl(e1['nvec'])} unnormierte Vektoren (u gleichverteilt in [0, 1]³)", **{f"({m[0]}, {m[1]})": ev.ganzzahl(e1["unnormiert"][m]) for m in X.MUSTER}, "Gleichstand": e1["unnormiert"]["Gleichstand"]},
        {"Gezählt über": f"{e1['n_fam']} Funktionen (Exponential und Potenz)", **{f"({m[0]}, {m[1]})": ev.ganzzahl(e1["fam"][m]) for m in X.MUSTER}, "Gleichstand": e1["fam"]["Gleichstand"]},
    ]
)
st.dataframe(zaehl, hide_index=True, width="stretch")
st.caption(f"LP-Spielraum (größtes ε mit beiden Ungleichungen ≥ ε bei 0 ≤ u0 ≤ u1 ≤ u2 ≤ 1): {ev.de(ev.nichtneg(e1['lp']), 6)}. Potenzfamilie mit Vermögen w = {ev.de(e1['w0'], 0)} GE.")
kind, text = ev.verdict_exp1(e1, XS)
getattr(st, kind)(text)

st.markdown("---")

# --- Experiment 2 ---------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 2: Wie genau muss die Struktur stimmen?")
st.caption(
    "Zähleinheit: Nutzenwerte t in [0, 1] (geschlossene Rechnung in Brüchen, mit einem Gitter von 1 Mio. Punkten und mit dem LP geprüft). "
    "Frage 2 vergleicht C mit D(q) = (x1: q, x0: 1 − q); die gemeinsame Konsequenz stimmt bei q = 1 − c. Beträge und Wahrscheinlichkeiten wie oben."
)
h1, h2 = st.columns(2)
h1.slider("q (%): Wahrscheinlichkeit von x1 in D", *bounds("e2_q"), key="e2_q", step=0.5, help=f"Bei der exakten Struktur ist q = 1 − c = {ev.de(float(e2['exakt']) * 100, 1)} %.")
h2.slider("t: Nutzenwert u(x1) der Befragten", *bounds("e2_t"), key="e2_t", step=0.001, help="Bei u(x0) = 0 und u(x2) = 1; die Markierung im Diagramm.")
n1, n2, n3, n4 = st.columns(4)
n1.metric("Fenster (B, C): von", ev.de(float(e2["lo"]), 4))
n2.metric("Fenster (B, C): bis", ev.de(float(e2["hi"]), 4))
n3.metric("Länge des Fensters", ev.pct(float(e2["laenge"]), 2))
n4.metric("LP-Spielraum", ev.de(ev.nichtneg(e2["eps"]), 4))
p1, p2 = st.columns([3, 2])
p1.plotly_chart(build_fenster(e2), width="stretch", key="chart_e2_fenster")
p2.plotly_chart(build_fenster_ueber_q(A_PCT, B_PCT, float(SS["e2_q"])), width="stretch", key="chart_e2_q")
if e2["werte"] is not None:
    st.caption(
        "EU der vier Lotterien beim gewählten t (normiert, u0 = 0, u2 = 1): "
        f"A = {ev.de(e2['werte'][0], 4)}, B = {ev.de(e2['werte'][1], 4)}, C = {ev.de(e2['werte'][2], 4)}, D(q) = {ev.de(e2['werte'][3], 4)}. "
        f"Muster bei diesem t: {ev.muster_text(e2['muster'])}."
    )
else:
    st.caption("Mit x1 = x0 oder x1 = x2 ist u(x1) festgelegt; es gibt keinen frei wählbaren Nutzenwert t.")
kind, text = ev.verdict_exp2(e2)
getattr(st, kind)(text)

st.markdown("---")

# --- Experiment 3 ---------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 3: Rauschen gegen Paradox")
st.caption(
    "Zähleinheit: simulierte Befragte (eine Wiederholung hat n Befragte, die beide Fragen beantworten; 1000 Wiederholungen). **Keine Messung an Menschen.** "
    "Modell (eigene Annahme): Befragte wählen B, wenn d + e₁ > 0, und C, wenn −d + e₂ > 0; d = EU(B) − EU(A) bei u0 = 0, u2 = 1; die Fehler e₁, e₂ sind normalverteilt mit Median 0 "
    "(Streuung s und s·Verhältnis, Korrelation r). Die Nutzenwerte t der Befragten sind normalverteilt um den Mittelwert."
)
r1, r2, r3 = st.columns(3)
r1.slider("Mittelwert von t in der Population", *bounds("e3_tmean"), key="e3_tmean", step=0.005, help="Bei t* ≈ 0,97 (Schwelle der Struktur 33 / 66 / 1 %) ist d im Mittel 0.")
r2.slider("Streuung von t in der Population", *bounds("e3_tsd"), key="e3_tsd", step=0.005, help="Standardabweichung der Nutzenwerte t der Befragten (0: alle gleich).")
r3.slider("Befragte je Wiederholung n", *bounds("e3_n"), key="e3_n", help="Anzahl simulierter Befragter, die beide Fragen beantworten; Beispielwert: 72.")
s1, s2, s3 = st.columns(3)
s1.select_slider("Rauschstärke s in Frage 1", C.E3_S, key="e3_s", help="Standardabweichung des Antwortfehlers in Einheiten der Nutzenspanne u(x2) − u(x0) = 1.")
s2.select_slider("Verhältnis der Stärken (Frage 2 : Frage 1)", C.E3_RATIO, key="e3_ratio", help="1 heißt gleiches normalverteiltes Rauschen in beiden Fragen, dann ist die Randsumme genau 1.")
s3.slider("Korrelation r der beiden Fehler", *bounds("e3_r"), key="e3_r", step=0.01, help="Wirkt auf die gemeinsame Häufigkeit (B, C), nicht auf die Randsumme.")
q1, q2, q3, q4 = st.columns(4)
q1.metric("P(B) (Rechnung)", ev.pct(e3["p_b"], 1))
q2.metric("P(C) (Rechnung)", ev.pct(e3["p_c"], 1))
q3.metric("P(B) + P(C)", ev.de(e3["summe"], 3), help="Schranke 3/2 bei Median-Null-Rauschen und gleicher Population; gleiches, stetig verteiltes symmetrisches Rauschen gibt genau 1.")
q4.metric("(B, C) gemeinsam (Simulation)", ev.pct(e3["sim_bc"], 1))
w1, w2 = st.columns(2)
w1.plotly_chart(build_randsumme(e3), width="stretch", key="chart_e3_summe")
w2.plotly_chart(build_rand_balken(e3), width="stretch", key="chart_e3_balken")
st.caption(
    "Links: die Summe der Anteile B und C in 1000 Wiederholungen mit den Marken 1, 3/2 und 119/72 (angenommene Beispielwerte: 82 % und 83 % bei je 72 Personen; 59 und 60 Personen, gerundet). "
    "Rechts: erwartete Anteile gegen die Simulation; die rote gestrichelte Marke (nur bei gleichem Rauschen) ist 1/4 + arcsin(r)/(2π), der größte Anteil von (B, C) über alle Nutzenwerte."
)
kind, text = ev.verdict_exp3(e3)
getattr(st, kind)(text)

st.markdown("---")

# --- Experiment 4 ---------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 4: Gewichtungsfunktion – erklären gegen prüfen")
st.caption(
    f"Zähleinheit: Parameterzellen (γ von 0,30 bis 1,50 in Schritten von 0,01 mal α von 0,50 bis 1,20 in Schritten von 0,05, zusammen {ev.S_ZELLEN}). "
    "Rangabhängiger Wert mit nur einer Gewichtungsfunktion w(p) (Form nach Tversky/Kahneman 1992), ohne Referenzpunkt und ohne Verlustaversion; keine Parameter wurden geschätzt. "
    "Die Beträge (Problem 1 und 2) sind die oben gewählten; Problem 3 und 4 haben feste Beträge (4000 / 3000 / 0; Beträge und Wahrscheinlichkeiten nach Kahneman/Tversky 1979, zitiert nach Brandstätter u. a. 2006)."
)
t1, t2, t3 = st.columns([1.4, 1, 1])
t1.radio("Frage-Paar", C.E4_PAARE, key="e4_paar", help="Problem 1 und 2: gemeinsame Konsequenz (die Beträge von oben). Problem 3 und 4: gemeinsamer Faktor (feste Beträge).")
t2.slider("γ (Gewichtung)", *bounds("e4_gamma"), key="e4_gamma", step=0.01, help="γ < 1: kleine Wahrscheinlichkeiten werden überbewertet, große unterbewertet, wobei der Wechsel von γ abhängt (bei γ = 0,61 bei etwa 0,34); γ > 1 verzerrt umgekehrt; γ = 1 ist keine Verzerrung. Der Regler steht bei 1; 0,61 ist der Wert, den Tversky und Kahneman 1992 an ihre Daten anpassten (Preset „Gewichtung (γ = 0,61)“).")
t3.slider("α (Wert)", *bounds("e4_alpha"), key="e4_alpha", step=0.01, help="Krümmung des Werts v(x) = (x − x0)^α. Der Regler steht bei 1; 0,88 ist der Wert, den Tversky und Kahneman 1992 an ihre Daten anpassten (Preset „Gewichtung (γ = 0,61)“).")
if SS["e4_paar"] == C.E4_PAARE[0]:
    u1, u2, u3, u4, u5 = st.columns(5)
    u1.metric("V(A)", ev.de(e4["werte"][0], 1))
    u2.metric("V(B)", ev.de(e4["werte"][1], 1))
    u3.metric("V(C)", ev.de(e4["werte"][2], 1))
    u4.metric("V(D)", ev.de(e4["werte"][3], 1))
    u5.metric("Muster", ev.muster_text(e4["muster"]))
else:
    u1, u2, u3, u4, u5 = st.columns(5)
    u1.metric("V(3000 sicher)", ev.de(e4["w34"][0], 1))
    u2.metric("V(4000 zu 80 %)", ev.de(e4["w34"][1], 1))
    u3.metric("V(4000 zu 20 %)", ev.de(e4["w34"][2], 1))
    u4.metric("V(3000 zu 25 %)", ev.de(e4["w34"][3], 1))
    u5.metric("Muster", f"({'sicher' if e4['s3'] else 'riskanter'}, {'riskanter' if e4['r4'] else 'sicherer'})")
st.plotly_chart(build_rdu_heatmap(e4["code"], float(SS["e4_gamma"]), float(SS["e4_alpha"])), width="stretch", key="chart_e4_heat")
z4 = e4["zaehl"]
st.caption(
    f"Die Heatmap zeigt das Muster von Problem 1 und 2 bei den gewählten Beträgen in jeder Zelle: (B, C) in {z4['BC']}, (A, D) in {z4['AD']}, (B, D) in {z4['BD']}, (A, C) in {z4['AC']} von {ev.S_ZELLEN} Zellen "
    f"(Gleichstände: {e4['gleich']}). Das zweite Paar (Problem 3 und 4, „sicher, riskanter“) trifft in {e4['sr']} Zellen zu; {e4['sr_in_bc']} davon liegen in (B, C)-Zellen. "
    "Gezählt wird mit den oben gewählten Beträgen und Wahrscheinlichkeiten."
)
kind, text = ev.verdict_exp4(e4)
getattr(st, kind)(text)
with st.expander("Anderes Risikomaß: CVaR der Gewinne (Zählung über 1000 Niveaus, in Brüchen gerechnet)"):
    cv = _cvar(XS, A_PCT, B_PCT)
    st.markdown(
        f"CVaR (Mittel der schlechtesten ε-Wahrscheinlichkeitsmasse der Gewinne) zu den Niveaus ε = 0,001 bis 1,000: (B, C) in **{cv['BC']}**, (A, D) in {cv['AD']}, (B, D) in {cv['BD']}, (A, C) in {cv['AC']} "
        f"der 1000 Niveaus, **Gleichstand in {cv['Gleichstand']}** (Zähleinheit Niveaus; Gleichstände zählen in keinem Muster). Das Allais-Muster erklärt dieser CVaR in keinem Niveau ohne Gleichstand; die meisten Gleichstände entstehen so: bei ε ≤ c = {100 - A_PCT - B_PCT} % haben beide Lotterien der zweiten Frage mindestens c Masse auf dem schlechtesten Ergebnis (CVaR gleich, Frage 2 indifferent). "
        "Bei a = 33 %, b = 1 % und den Betragssätzen 0 / 2400 / 2500 sowie −100 / 190 / 200 sind das 660 der 661 Gleichstände (ε ≤ 0,66); das 661. Niveau ist ε = 0,91 bei den Beträgen 0 / 2400 / 2500 und ε = 0,96 bei der Kapazitätsvariante, dort ergeben beide Fragen gleiche Werte. "
        "Gilt für diese Definition (Gewinne, nicht Kosten) und diese Lotterien; andere Risikomaße und die Mischung mit dem Mittel sind nicht gerechnet."
    )

st.markdown("---")

# --- Experiment 5 ---------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 5: Ellsberg – eine Wahrscheinlichkeit reicht nicht")
st.caption(
    "Zähleinheit: Priors (2001 Werte p_B = k/3000) und Intervalle (Raster). Urne nach Ellsberg 1961 (zitiert nach Gilboa/Marinacci 2011, Abschnitt 2.3, dort mit anderen Farben): 30 rote Kugeln, 60 schwarze oder gelbe in unbekanntem Verhältnis, "
    "p_B der Anteil schwarz zwischen 0 und 2/3. Wetten (Gewinn W bei Treffer): A rot, B schwarz, C rot oder gelb, D schwarz oder gelb. Bekanntes Muster: A vor B und D vor C (so bei Gilboa/Marinacci; einen Anteil der Befragten nennt diese Demo nicht). "
    "Kapazitätsfall mit Spanne: ausgedacht, G (+200 bei hoher, −100 bei niedriger Nachfrage) gegen K (sicher +30), P(hoch) nur als Intervall bekannt."
)
wahl = st.radio("Wetten", C.E5_WAHL, key="e5_wahl", horizontal=True, help="Die Urne oder der ausgedachte Kapazitätsfall mit unbekannter Wahrscheinlichkeit.")
urne = wahl == C.E5_WAHL[0]
v1, v2, v3, v4, v5 = st.columns(5)
v1.slider(("Ein Prior: p_B = k/90" if urne else "Ein Prior: P(hoch) = k/60"), *bounds("e5_pb"), key="e5_pb", help="Ein einzelner Prior; ein Wert für die ganze Wahrscheinlichkeit.")
v2.slider(("untere Grenze l = k/90" if urne else "untere Grenze l = k/60"), *bounds("e5_l"), key="e5_l", help="Intervall der Priors [l, u]; vertauschte Grenzen werden sortiert gelesen.")
v3.slider(("obere Grenze u = k/90" if urne else "obere Grenze u = k/60"), *bounds("e5_u"), key="e5_u", help="Intervall der Priors [l, u]; vertauschte Grenzen werden sortiert gelesen.")
v4.slider("α in Prozent (100 = Maxmin)", *bounds("e5_alpha"), key="e5_alpha", help="Gewicht auf den schlechtesten Prior im Intervall; der Rest geht auf den besten. 100 ist Maxmin, 0 ist Maxmax.")
v5.select_slider("Gewinn W", C.E5_W, key="e5_w", disabled=not urne, help="Gewinn bei Treffer; er kürzt sich heraus (gilt nur bei der Urne).")
if SS["e5_l"] > SS["e5_u"]:
    st.caption("Die Grenzen l und u sind vertauscht; gelesen wird [min, max].")
if urne:
    e5 = _e5u(int(SS["e5_pb"]), int(SS["e5_l"]), int(SS["e5_u"]), int(SS["e5_alpha"]), int(SS["e5_w"]))
    zeilen5 = pd.DataFrame(
        {
            "Wette": ["A (rot)", "B (schwarz)", "C (rot oder gelb)", "D (schwarz oder gelb)"],
            f"Ein Prior p_B = {ev.bruch(e5['p_b'])}": [ev.bruch(e5["einzel"][k]) for k in "ABCD"],
            f"α-Maxmin über [{ev.bruch(e5['l'])}, {ev.bruch(e5['u'])}], α = {ev.bruch(e5['alpha'])}": [ev.bruch(e5["regel"][k]) for k in "ABCD"],
        }
    )
    st.dataframe(zeilen5, hide_index=True, width="stretch")
    x1, x2, x3, x4 = st.columns(4)
    x1.metric("Ein Prior: A vor B?", "ja" if e5["ein_ab"] else "nein")
    x2.metric("Ein Prior: D vor C?", "ja" if e5["ein_dc"] else "nein")
    x3.metric("Regel: A vor B?", "ja" if e5["ab"] else "nein")
    x4.metric("Regel: D vor C?", "ja" if e5["dc"] else "nein")
    st.plotly_chart(
        build_intervall_gitter(_urne_gitter(int(SS["e5_alpha"]), int(SS["e5_w"])), ("rgba(150,150,150,0.55)", C.MUSTER_FARBEN[1], C.MUSTER_FARBEN[2], C.MUSTER_FARBEN[0]),
                               ["keine Wahl erklärt", "nur A vor B", "nur D vor C", "beide Wahlen erklärt"], int(SS["e5_l"]), int(SS["e5_u"]), "obere Grenze u (Rasterpunkt k)"),
        width="stretch", key="chart_e5_urne",
    )
    st.caption("Raster: l und u in Neunzigsteln (k/90, k = 0 bis 60, also p_B bis 2/3); 1891 Intervalle mit l ≤ u. Bei α = 100 (Maxmin) liegt „beide Wahlen erklärt“ genau bei l < 1/3 < u (k = 30 ist 1/3).")
    kind, text = ev.verdict_exp5_urne(e5)
else:
    e5 = _e5k(int(SS["e5_pb"]), int(SS["e5_l"]), int(SS["e5_u"]), int(SS["e5_alpha"]))
    zeilen5 = pd.DataFrame(
        {
            "Wahl": ["G (+200 / −100)", "K (sicher +30)"],
            f"Ein Prior P(hoch) = {ev.bruch(e5['p'])} (Erwartungswert, GE)": [ev.de(float(e5["ew_p"]), 2), "30,00"],
            f"α-Maxmin über [{ev.bruch(e5['l'])}, {ev.bruch(e5['u'])}], α = {ev.bruch(e5['alpha'])} (GE)": [ev.de(float(e5["wert"]), 2), "30,00"],
        }
    )
    st.dataframe(zeilen5, hide_index=True, width="stretch")
    x1, x2, x3 = st.columns(3)
    x1.metric("Schwelle p*", f"{ev.bruch(e5['pstern'])} ≈ {ev.de(float(e5['pstern']), 4)}", help="Ein Prior wählt G genau bei P(hoch) > p*.")
    x2.metric("Ein Prior wählt", "G" if e5["g_ein"] else "K")
    x3.metric("Regel wählt", "G" if e5["g_regel"] else "K")
    st.plotly_chart(
        build_intervall_gitter(_kap_gitter(int(SS["e5_alpha"])), ("rgba(150,150,150,0.55)", C.MUSTER_FARBEN[0]), ["Regel wählt K", "Regel wählt G"],
                               int(SS["e5_l"]), int(SS["e5_u"]), "obere Grenze u (Rasterpunkt k)"),
        width="stretch", key="chart_e5_kap",
    )
    st.caption("Raster: l und u in Sechzigsteln (k/60); bei Maxmin (α = 100) wählt die Regel G genau bei l > 13/30 (k > 26).")
    kind, text = ev.verdict_exp5_kap(e5)
getattr(st, kind)(text)

st.markdown("---")

# --- Grenzen --------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist |
|---|---|
| **Gemeinsame Konsequenz** (q = 1 − c, drei Ergebnisse) | Schon ein Prozentpunkt weniger (q = 33 % statt 34 %) öffnet ein Fenster von 1/34 der normierten Nutzenwerte; bei q = 35 % gibt es keins. Der Satz „kein Nutzenvektor erklärt (B, C)“ gilt also nur für q ≥ 1 − c (Experiment 2). Bleibt die gemeinsame Konsequenz erhalten (q = 1 − c), gilt er für jede Struktur mit a + b + c = 1. Ob Befragte die Zahlen so genau lesen, ist nicht gemessen. |
| **Muster zählen** | Die Algebra sagt nichts über die Häufigkeit. Mit Median-Null-Rauschen und gleicher Population ist die Randsumme höchstens 3/2; das gemeinsame Muster (B, C) hat bei gleichem unabhängigem Rauschen in beiden Fragen höchstens 1/4, bei stark korreliertem bis nahe 1/2 und bei ungleicher Streuung auch darüber (Schnellstart-Preset „Rauschen (je 72 Personen)“: 72 Befragte je Wiederholung, Rauschen in Frage 2 zehnmal so stark wie in Frage 1, Streuung von t 0,005: 37,2 %): diese Schranke hängt an der Unabhängigkeit und an gleicher Streuung, die Randsumme nicht (Experiment 3). |
| **Ein Modell, das es erklärt** | Die Gewichtungsfunktion erklärt (B, C) bei γ < 1 und in anderen Zellen bei der entgegengesetzten Verzerrung (γ > 1) das Gegenteil (A, D); ihr Inhalt ist das Vorzeichen von γ − 1. Die Zählung gilt für das Gitter der Zellen, nicht für die angepassten Werte α = 0,88 und γ = 0,61. Das zweite Paar ist dieselbe Familie, keine unabhängige Prüfung (Experiment 4). |
| **Maxmin über Priors** | Maxmin erklärt die Ellsberg-Wahlen, sagt aber, wenn die bekannte Vergleichswahrscheinlichkeit im Intervall liegt, nie eine Vorliebe für die unbekannte Wette voraus; die Experimente von Kocher, Lahno und Trautmann zeigen neben dem Meiden auch das Vorziehen (Experiment 5). |
| **Anderes Risikomaß** | Der CVaR der Gewinne erklärt das Muster in keinem Niveau ohne Gleichstand; in den 660 Niveaus ε ≤ 0,66 ist er in Frage 2 indifferent (beide Lotterien haben mindestens 66 % Masse auf dem schlechtesten Ergebnis; ein 661. Gleichstandsniveau steht im Expander von Experiment 4), widerspricht dem Muster also nicht, erklärt es aber auch nicht. Gemessen nur für diese Definition und diese Lotterien. |
"""
)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/erwartungsnutzen-grenze-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind drei Ergebnisse $x_0 < x_1 < x_2$ (in GE), Wahrscheinlichkeiten $a, b, c \ge 0$ mit $a + b + c = 1$ und eine Nutzenfunktion $u$ (nur monoton). Gesucht ist, ob ein Wahlmuster durch einen Erwartungsnutzen beschrieben werden kann.

| Symbol | Bedeutung |
|---|---|
| $x_0, x_1, x_2$ | niedrigstes, mittleres, höchstes Ergebnis (GE) |
| $a, b, c$ | Wahrscheinlichkeit von $x_2$, von $x_0$ in $A$, der gemeinsamen Konsequenz „$x_1$ in $A$“ |
| $A, B, C, D$ | die vier Lotterien (siehe unten) |
| $u_i = u(x_i)$ | Nutzen des Ergebnisses $x_i$; normiert $u_0 = 0$, $u_2 = 1$, $t = u_1$ |
| $q$ | Wahrscheinlichkeit von $x_1$ in $D$ (die exakte Struktur hat $q = 1 - c$) |
| $\rho$ | Risikotoleranz bei $u(v) = -e^{-v/\rho}$, $\rho_A$ der Wechselpunkt |
| $d$ | $d = EU(B) - EU(A)$ einer Befragten |
| $e_1, e_2$ | Antwortfehler mit Median 0 (Streuung $s$, Korrelation $r$) |
| $w(p), v(x)$ | Gewichtungsfunktion und Wert im rangabhängigen Wert (Form nach Tversky/Kahneman 1992) |
| $[l, u]$ | Intervall der Priors $p_B$ bzw. $P(\text{hoch})$ |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/erwartungsnutzen-grenze-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind drei Ergebnisse $x_0 \le x_1 \le x_2$ mit $x_0 < x_2$ (in GE; bei $x_1 = x_0$ oder $x_1 = x_2$ steht $u_1$ fest), Wahrscheinlichkeiten $a, b, c \ge 0$ mit $a + b + c = 1$ und eine Nutzenfunktion $u$ (nur monoton). Gesucht ist, ob eine Wahlkombination durch einen Erwartungsnutzen beschrieben werden kann.

| Symbol | Bedeutung |
|---|---|
| $x_0, x_1, x_2$ | niedrigstes, mittleres, höchstes Ergebnis (GE) |
| $a, b, c$ | Wahrscheinlichkeit von $x_2$, von $x_0$ in $A$, der gemeinsamen Konsequenz „$x_1$ in $A$“ |
| $A, B, C, D$ | die vier Lotterien (siehe unten) |
| $u_i = u(x_i)$ | Nutzen des Ergebnisses $x_i$; normiert $u_0 = 0$, $u_2 = 1$, $t = u_1$ |
| $q$ | Wahrscheinlichkeit von $x_1$ in $D$ (die exakte Struktur hat $q = 1 - c$) |
| $\rho$ | Risikotoleranz bei $u(v) = -e^{-v/\rho}$, $\rho_A$ der Wechselpunkt |
| $d$ | $d = EU(B) - EU(A)$ einer Befragten |
| $e_1, e_2$ | Antwortfehler mit Median 0 (Streuung $s$, Korrelation $r$) |
| $w(p), v(x)$ | Gewichtungsfunktion und Wert im rangabhängigen Wert (Form nach Tversky/Kahneman 1992) |
| $[l, u]$ | Intervall der Priors $p_B$ bzw. $P(\text{hoch})$ |

**Lotterien.** $A = (x_2: a,\; x_1: c,\; x_0: b)$, $B = (x_1 \text{ sicher})$, $C = (x_2: a,\; x_0: b + c)$, $D = (x_1: 1 - c,\; x_0: c)$. Frage 1 wählt zwischen $B$ und $A$, Frage 2 zwischen $C$ und $D$.

**Zeilen im Nutzenvektor.** Mit $EU(L) = \sum_i p_i\, u(x_i)$ gilt

$$B \succ A \iff (-b,\; 1 - c,\; -a) \cdot (u_0, u_1, u_2) > 0, \qquad C \succ D \iff (b,\; -(1 - c),\; a) \cdot (u_0, u_1, u_2) > 0 .$$

Die beiden Zeilen addieren sich zum Nullvektor; also können $B \succ A$ und $C \succ D$ nie zugleich gelten (ebenso $A \succ B$ und $D \succ C$). Jede Zeile hat die Koeffizientensumme 0, darum ändert $u \to \alpha u + \beta$ mit $\alpha > 0$ keine Wahl.

**Schwelle.** Bei $u_0 = 0$, $u_2 = 1$ gilt $B \succ A \iff t > \frac{a}{a + b}$ und $C \succ D \iff t < \frac{a}{a + b}$ (für $q = 1 - c$); beide Fragen kippen bei demselben $t$. Bei $q \neq 1 - c$ gilt $C \succ D(q) \iff t < a/q$, und (B, C) ist für $t \in \left(\frac{a}{a+b},\; \min\left(1, \frac{a}{q}\right)\right)$ möglich.

**Exponentialnutzen.**

$$t(\rho) = \frac{1 - e^{-(x_1 - x_0)/\rho}}{1 - e^{-(x_2 - x_0)/\rho}}; \qquad \rho_A:\; t(\rho_A) = \frac{a}{a + b} .$$

**Antwortrauschen.** Befragte wählen $B$, wenn $d + e_1 > 0$, und $C$, wenn $-d + e_2 > 0$. Für $d > 0$ gilt $P(B) \le 1$ und $P(C) = P(e_2 > d) \le \tfrac12$, für $d < 0$ spiegelbildlich; also

$$P(B) + P(C) \le \tfrac32 \quad\text{(Median 0, gleiche Population)}, \qquad P(B) + P(C) = 1 \quad\text{(gleiches, stetig verteiltes symmetrisches Rauschen)} .$$

Bei gleichem Probit-Rauschen und Korrelation $r$ ist der größte Anteil von (B, C) über $d$ gleich $\tfrac14 + \frac{\arcsin r}{2\pi}$.

**Rangabhängiger Wert.** Hier steht $x_i$ für das $i$-beste Ergebnis einer Lotterie ($i = 1$ ist das höchste, die Ergebnisse laufen also absteigend, anders als oben bei $x_0 \le x_1 \le x_2$), $P_i$ ist die Wahrscheinlichkeit, mindestens $x_i$ zu erhalten, und für $i = 1$ ist $P_{i-1} = P_0 = 0$ (die kumulierte Summe beginnt bei 0):

$$V(L) = \sum_i v(x_i)\,\bigl[w(P_i) - w(P_{i-1})\bigr], \qquad v(x) = (x - x_0)^{\alpha}, \qquad w(p) = \frac{p^{\gamma}}{\bigl(p^{\gamma} + (1 - p)^{\gamma}\bigr)^{1/\gamma}} .$$

Ein Gleichstand der beiden Werte (Abstand höchstens $10^{-12}$) zählt im Gitter in Frage 1 als $A$ und in Frage 2 als $D$; im Gitter von Experiment 4 gibt es bei a = 33 % und b = 1 % keinen.

**Ellsberg.** Urne mit 30 roten und 60 schwarzen oder gelben Kugeln in unbekanntem Verhältnis. Gewinnwahrscheinlichkeiten $A = \tfrac13$, $B = p_B$, $C = 1 - p_B$, $D = \tfrac23$ mit $0 \le p_B \le \tfrac23$. Dann ist $A \succ B \iff p_B < \tfrac13$ und $D \succ C \iff p_B > \tfrac13$: kein einzelner Prior erklärt beide. Maxmin über $[l, u]$ erklärt beide genau bei $l < \tfrac13 < u$; $\alpha$-Maxmin über $[0, \tfrac23]$ genau bei $\alpha > \tfrac12$.

**Annahmen und Grenzen.** Drei Ergebnisse, gemeinsame Konsequenz; Rauschen mit Median 0 und gleicher Population, die Fehler hängen nicht vom Nutzenwert $d$ ab (eigene Modellannahme); die Parameter $\alpha = 0{,}88$ und $\gamma = 0{,}61$ sind die Werte, die Tversky und Kahneman (1992) an ihre Daten anpassten (zitiert nach Brandstätter u. a. 2006), die Zählungen gelten für das Parametergitter, nicht für diese beiden Werte. Keine Messung an Menschen.

**Literatur.** Gelesen: R. A. Briggs, *Normative Theories of Rational Choice: Expected Utility*, Stanford Encyclopedia of Philosophy, Abschnitt 3.2.2 (Allais und Ellsberg); T. Sarver, Folien *Puzzles and Paradoxes for Expected Utility* (Duke University; die beiden Fragen mit 0 / 2400 / 2500) und *Responses to Puzzles*; Brandstätter, Gigerenzer, Hertwig (2006), Psychological Review 113, 409–432 (Problem 3 und 4; Gewichtungsfunktion und Parameter von 1992); Peters u. a. (2020), arXiv:2005.00056 (Form von $w$); Gilboa, Marinacci, *Ambiguity and the Bayesian Paradigm*, IGIER-Arbeitspapier 379 (Ellsberg-Urne, Maxmin); Kocher, Lahno, Trautmann, *Ambiguity aversion is the exception*, Münchner Diskussionspapier 2015-2. Nicht selbst gelesen und nur danach zitiert: Allais (1953), Ellsberg (1961), Gilboa und Schmeidler (1989), Kahneman und Tversky (1979), Tversky und Kahneman (1992).
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zur Reihe: [Entscheidungsanalyse: Information, Risiko, Grenzen](https://sebastianhanisch.net/konzepte-entscheidungsanalyse.html)."
)

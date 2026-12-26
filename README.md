# Wo der Erwartungsnutzen endet – Streamlit-Demo

<!-- TODO nach dem Deploy: direkt hierher den Live-Link setzen (Leerzeile davor und danach):
**[→ Demo live ausprobieren](https://sebastianhanisch-erwartungsnutzen-grenze-demo.streamlit.app/)** -->

Konzepte-Demo zur **Entscheidungsanalyse** für die Website „Sebastian Hanisch – Operations Research und Machine Learning“. Die Demos zur Entscheidungsanalyse nehmen Annahmen der Entscheidung unter Unsicherheit eine nach der anderen heraus; diese Demo hebt die Annahme darunter auf, **dass es für jede Wahl überhaupt einen Erwartungsnutzen gibt** (eine Nutzenfunktion über Ergebnisse und eine einzige Wahrscheinlichkeitsverteilung). Die Nachbar-Demos [`nutzen-erheben-demo`](https://github.com/sebastian-hanisch/nutzen-erheben-demo) (Nutzen mit Rauschen erheben, ein Parameter) und [`baum-waechst-demo`](https://github.com/sebastian-hanisch/baum-waechst-demo) (der Baum ist nicht mehr aufschreibbar) gehören zum selben Themenfeld; das Rauschmodell hier (Antwortfehler einer binären Wahl) ist ein anderes als das dort (Normalrauschen auf einer Antwort). Exponentialnutzen und Sicherheitsäquivalent als Ziel rechnet [`kuchen-vergroessern-demo`](https://github.com/sebastian-hanisch/kuchen-vergroessern-demo) (Risikoteilung, andere Frage); den CVaR als Ziel behandelt [`cvar-demo`](https://github.com/sebastian-hanisch/cvar-demo) mit Kosten, hier steht nur eine Zählung des CVaR der Gewinne.

**Vehikel:** der ausgedachte **Kapazitätsfall** (G: +200 GE bei hoher, −100 GE bei niedriger Nachfrage; K: sicher +30 GE; P(hoch) = 1/2), für das Paar um **einen** weiteren ausgedachten Betrag ergänzt (ein Mietvertrag mit Festpreis, sicher +190 GE). **Alle Beträge der Kapazitätsvariante sind ausgedacht; das Beispiel ist ein Modell, kein Fall.** Die Beträge 0 / 2400 / 2500 sind ein zweiter Satz (mit ihnen zeigten Kahneman/Tversky 1979 diese Struktur, Problem 1 und 2; zitiert nach Folien von Sarver, siehe Quellen).

## Warum dieses Problem

Zwei Antwortmuster gelten als Grenze des Erwartungsnutzens: im Allais-Paradoxon die Wahl „B vor A“ zusammen mit „C vor D“ (in dieser README kurz das Muster (B, C), auch „Allais-Muster“), in der Ellsberg-Urne „A vor B“ zusammen mit „D vor C“. Beide sind **Rechnungen**: beim Erwartungsnutzen (eine Nutzenfunktion über die Ergebnisse, die Wahrscheinlichkeiten unverändert als Gewichte) addieren sich die zugehörigen Ungleichungen zu 0 > 0. Das gilt nur für den Erwartungsnutzen: eine Gewichtungsfunktion, die die Wahrscheinlichkeiten verzerrt, erklärt (B, C) (Experiment 4). Die Falle ist der Schluss vom Wahlmuster auf eine Theorie („Menschen irren“, „Erwartungsnutzen ist widerlegt“, „Prospect Theory ist bestätigt“): die Algebra steht auf einer Messerschneide, sie sagt nichts über die Häufigkeit des Musters, und ein Modell, das das Muster „erklärt“, erklärt oft bei der entgegengesetzten Verzerrung auch das Gegenteil (Gewichtungsfunktion: (B, C) in 920, (A, D) in 441 von 1815 Zellen eines selbst gewählten Parametergitters, keine Häufigkeit von Menschen). Neu ist nichts an den Aussagen (alles ist Lehrbuch); neu ist die Vorführbarkeit mit Zähleinheiten.

## Modell

Drei Ergebnisse x0 ≤ x1 ≤ x2 mit x0 < x2 (in GE; die App lässt auch x1 = x0 oder x1 = x2 zu, dann steht u(x1) fest), Wahrscheinlichkeiten a = 33 %, b = 1 %, c = 66 %. Vier Lotterien (Frage 1: B gegen A, Frage 2: C gegen D):

- A = (x2: a, x1: c, x0: b), B = x1 sicher, C = (x2: a, x0: b + c), D = (x1: 1 − c, x0: c).

Zeilen im Nutzenvektor (u0, u1, u2): „B vor A“ ist (−b, 1 − c, −a) · u > 0, „C vor D“ ist das Negative davon. **Normierung** u0 = 0, u2 = 1, t = u1; sie ist zulässig, weil jede Zeile die Koeffizientensumme 0 hat. Die Formeln stehen im 📐-Expander der App, Rauschmodell (Median-Null-Rauschen, gleiche Population) und Rangabhängiger Wert dort mit Konventionstabelle.

**Ellsberg-Urne** (Experiment 5; Aufbau nach Ellsberg 1961, zitiert nach Gilboa/Marinacci 2011, Abschnitt 2.3, dort mit anderen Farben): 30 rote Kugeln und 60 schwarze oder gelbe in unbekanntem Verhältnis; p_B, der Anteil schwarz, liegt zwischen 0 und 2/3. Wetten mit Gewinn W bei Treffer: A rot, B schwarz, C rot oder gelb, D schwarz oder gelb. Die Gewinnwahrscheinlichkeiten sind A = 1/3, B = p_B, C = 1 − p_B, D = 2/3. Das bekannte Muster ist „A vor B“ zusammen mit „D vor C“ (so bei Gilboa/Marinacci); einen Anteil der Befragten nennt diese Demo nicht.

**Zweites Paar** (Experiment 4, Problem 3 und 4; Beträge und Wahrscheinlichkeiten nach Kahneman/Tversky 1979, zitiert nach Brandstätter u. a. 2006): Problem 3 stellt 3000 sicher gegen 4000 mit 80 % (sonst 0), Problem 4 stellt 4000 mit 20 % gegen 3000 mit 25 % (sonst 0). Das Muster „sicher, riskanter“ heißt: in Problem 3 die sichere Wahl, in Problem 4 die riskantere. „Trifft zu“ gilt in einer Zelle, wenn der rangabhängige Wert beide Wahlen strikt (Abstand über 1e-12) so ergibt.

**Experimente und Zähleinheit:** Experiment 1 „Drei Zeilen, ein Widerspruch“ (Nutzenvektoren und Nutzenfunktionen), Experiment 2 „Wie genau muss die Struktur stimmen?“ (Nutzenwerte t), Experiment 3 „Rauschen gegen Paradox“ (simulierte Befragte), Experiment 4 „Gewichtungsfunktion – erklären gegen prüfen“ (Parameterzellen γ × α), Experiment 5 „Ellsberg – eine Wahrscheinlichkeit reicht nicht“ (Priors und Intervalle).

## Methodik

- **Brüche statt Gleitkomma** (`fractions`) für Zeilen, Schwellen, Fenster, Prior-Mengen und alle Zählungen im Ellsberg-Teil; Gleitkomma nur für Nutzenfunktionen, Zufallsstichproben und den rangabhängigen Wert.
- **LP-Spielraum** (`scipy.optimize.linprog`, HiGHS): größtes ε, mit dem beide Ungleichungen ≥ ε bei 0 ≤ u0 ≤ u1 ≤ u2 ≤ 1 gelten; die Monotoniezeilen gehören dazu (ohne sie findet das LP bei verletzter Struktur Scheinlösungen mit fallendem u).
- **Zufall nur über den ganzzahligen SplitMix64** (`egr_rng.py`, `egr_rngvec.py`; Zufalls-Seed in der Seitenleiste); Normalzahlen über Box-Muller mit einem Logarithmus und Kosinus aus Grundrechenarten, damit Windows und Linux dieselben Zahlen liefern sollen (Ziel; in den Tests gelten Zählungen aus Zufallsströmen als Band, exakt nur Brüche).
- **Antwortrauschen:** Befragte wählen B, wenn d + e₁ > 0, und C, wenn −d + e₂ > 0 (d = EU(B) − EU(A)); die Fehler e₁, e₂ sind normalverteilt mit Median 0 und hängen nicht vom Nutzenwert der Person ab. Das ist eine eigene Annahme dieser Demo, keine Quelle. Die Standardeinstellungen der App rechnen mit gleichem Rauschen in beiden Fragen (Verhältnis 1, Streuung s = 0,01 der Fehler in Einheiten der Nutzenspanne, Korrelation r = 0, t normalverteilt mit Mittelwert 0,98 und Streuung 0,01, n = 72 Befragte je Wiederholung); der Schnellstart-Button „Rauschen (je 72 Personen)“ (ein Preset) ändert davon nur: s = 0,003 in Frage 1 und 0,03 in Frage 2 (Verhältnis 10), Streuung von t 0,005.
- **Rangabhängiger Wert** mit der Gewichtungsfunktion w(p) = p^γ/(p^γ + (1 − p)^γ)^(1/γ) (Form nach Tversky/Kahneman 1992, zitiert nach Brandstätter u. a. 2006 und Peters u. a. 2020) und v(x) = (x − x0)^α. Die Wahrscheinlichkeiten laufen ganzzahlig in Hundertsteln, damit die kumulierte Summe genau 1 ist. **Gleichstand** (Abstand der beiden Werte höchstens 1e-12) zählt im Gitter in Frage 1 als A und in Frage 2 als D; die App zeigt die Zahl der Gleichstände an. Im Gitter dieser README (a = 33 %, b = 1 %, beide Betragssätze) gibt es keinen (0 von 1815 Zellen), die Zählungen 920 / 441 und 877 / 511 hängen also nicht an dieser Regel; bei anderen Beträgen oder Wahrscheinlichkeiten können Gleichstände vorkommen und würden die Zählungen verschieben. Beim CVaR dagegen zählen Gleichstände in keinem Muster, sie stehen in einer eigenen Spalte.
- **Potenznutzen** der Einzelprüfung und der Funktionenzählung: u(v) = (w + v)^(1 − γ)/(1 − γ) (γ = 1: Logarithmus) mit dem Anfangsvermögen w, das die Demo festlegt: 1 GE, wenn alle Ergebnisse nichtnegativ sind (0 / 2400 / 2500), sonst so viel, dass das schlechteste Ergebnis 50 GE Vermögen lässt (150 GE bei x0 = −100). Das ist eine Setzung der Demo, nur w + x0 > 0 ist nötig.
- Alles rechnet live; es gibt **keine eingefrorenen Messreihen**. Laufzeit (Messung dieser README auf dem Entwicklungsrechner, nicht im Test): die erste Rechnung der ganzen Seite etwa 2 Sekunden, ein Reglerwechsel danach unter 0,3 Sekunden (`st.cache_data`).

## Befunde (gemessen, keine Behauptungen)

Die Zahlen gelten **in diesem Modell**: drei Ergebnisse, a = 33 %, b = 1 %, Kapazitätsvariante (−100 / 190 / 200 GE, ausgedacht), soweit nicht anders genannt. Spalte „Beleg“: Test in `tests/test_claims.py` (dort die Zahlen der Zeile, Band oder exakt) und die Orakel-Tests in `tests/test_oracle_erwartungsnutzen_grenze.py`.

| Frage | Befund | Beleg |
|---|---|---|
| Zeilen von Hand | EW(A) = 190,4, EW(B) = 190, EW(C) = −1, EW(D) = −1,4 GE: risikoneutral (A, C). Zeilen (−1/100, 17/50, −33/100) und das Negative davon; **Summe = Nullvektor in Brüchen** | `test_claims.py::test_zeilen_von_hand`, `tests/test_allais.py` |
| Gilt das nur für 33/66/1 %? | In 10 000 zufälligen Strukturen (a, b, c > 0, Summe 1; a und b Vielfache von 1/10, 1/20, 1/100 oder 1/1000) ist die Zeilensumme in 10 000 exakt Null (die Summe folgt algebraisch aus a + b + c = 1; die Zählung prüft den Code, nicht die Algebra) | `test_claims.py::test_zeilensumme_in_zufallsstrukturen` |
| Schwelle | B vor A genau bei t > 33/34 ≈ 0,9706, C vor D genau bei t < 33/34: **beide Fragen kippen bei demselben t** | `test_claims.py::test_zeilen_von_hand` |
| Wechselpunkt bei Exponentialnutzen | ρ_A = 1183,8 GE (Kapazitätsvariante; darüber (A, C), darunter (B, D)); t(ρ → ∞) = 29/30 (linearer Nutzen). Bei den Beträgen 0 / 2400 / 2500 ist ρ_A = 4107,8 GE (t bei linearem Nutzen 24/25) | `test_claims.py::test_wechselpunkt` |
| LP-Spielraum | 0 für die Struktur; höchstens 1e-9 in 300 Zufallsstrukturen | `test_claims.py::test_lp_spielraum` |
| Zufallsvektoren (Zufalls-Seed 160102, 1 Mio. normiert: u0 = 0, u2 = 1, t gleichverteilt) | (A, C) 970 357, (B, D) 29 643 (erwartet 1/34 · 10⁶ = 29 412), (B, C) 0, (A, D) 0. Unnormiert (u gleichverteilt in [0, 1]³, das schließt nicht monotone Vektoren ein; die Aufteilung in etwa je die Hälfte folgt aus der Punktsymmetrie des Würfels, nicht aus der Monotonie): (A, C) 500 355, (B, D) 499 645, (B, C) 0, (A, D) 0. **Die Anteile von (B, D) und (A, C) hängen an der Verteilung der Vektoren (1/34 gegen 1/2), die Null bei (B, C) nicht.** | `test_claims.py::test_zufallsvektoren` (Band ± 600) |
| Nutzenfunktionen (1000 Exponential, ρ von 5 bis 10⁷, logarithmisch; 400 Potenz, γ von 0,05 bis 12 ohne γ = 1) | Beträge 0 / 2400 / 2500 (Vermögen 1 GE): (A, C) 585, (B, D) 815 (zusammen 1400); Kapazitätsvariante (Vermögen 150 GE): (A, C) 652, (B, D) 748 (zusammen 1400); (B, C) und (A, D) in beiden Sätzen **0 von 1400**. Zähleinheit sind die 1400 Funktionen; jede liefert einen Nutzenwert t, und beide Fragen kippen bei t* = 33/34, darum ergibt jede Funktion (A, C) oder (B, D) | `test_claims.py::test_funktionsfamilien` (Band ± 2) |
| Strukturbruch D(q) = (x1: q, x0: 1 − q) | Fenster (B, C) auf der t-Achse: q = 34 % kein Fenster; q = 33,5 %: 33/2278 = 1,45 % der normierten Nutzenwerte; q ≤ 33 %: 1/34 = 2,94 %; q = 35 % kein Fenster (das Fenster öffnet sich nur nach unten, bei q ≥ 34 % ist es leer). LP-Spielraum positiv genau dann, wenn das Fenster nicht leer ist (6 von 6 geprüften q). Beispiel u = (0, 49/50, 1): bei q = 33 % (B, C), bei q = 34 % (B, D) | `test_claims.py::test_strukturbruch`, Orakel-Test Schwelle gegen LP und Gitter |
| Randsumme | Mit Median-Null-Rauschen in beiden Fragen und gleicher Population gilt P(B) + P(C) ≤ 3/2 (Herleitung im 📐-Expander, kein Quellenbefund); bei gleichem, stetig verteiltem symmetrischem Rauschen genau 1; Zweipunkt-Rauschen erreicht 3/2 | `test_claims.py::test_randsumme`, `tests/test_eigenschaften_erwartungsnutzen_grenze.py` |
| Gemeinsames Muster (B, C) bei normalverteiltem Rauschen mit gleicher Streuung, Korrelation r der Fehler | Höchstens 1/4 + arcsin(r)/(2π): r = 0: 0,2500; r = 0,5: 0,3333; r = 0,9: 0,4282; r = 0,99: 0,4775 (Formel gegen `scipy.stats.multivariate_normal` gegen Simulation mit 200 000 Befragten, Band 0,004). **Diese Schranke hängt an der Normalverteilung, an gleicher Streuung in beiden Fragen und an der Korrelation r (1/4 bei unabhängigem Rauschen), die Randsumme nicht** | `test_claims.py::test_orthant`, Orakel-Test Orthantformel |
| Angenommene Beispielwerte | 82 % wählen B, 83 % wählen C, je N = 72 (59 und 60 Personen, gerundet): Summe 119/72 = 1,653, Standardfehler der Summe 0,0631, also 2,42 Standardfehler über 3/2; größte Wahrscheinlichkeit, bei p₁ + p₂ = 3/2 die Summe 119 oder mehr zu sehen: 0,0188 (bei p₁ = p₂ = 3/4; der Wert bei 3/4 ist exakt in Brüchen gerechnet, das Maximum über p₁ ist eine Suche auf einem Gitter von 500 Schritten in Gleitkomma). **Voraussetzung beider Rechnungen:** zwei unabhängige Stichproben von je 72 Personen (Standardfehler als Näherung für unabhängige Gruppen, zwei unabhängige Binomialzahlen); bei denselben 72 Personen, die beide Fragen beantworten, sind die Anteile nicht unabhängig | `test_claims.py::test_kt_beispielwerte` |
| Preset „Rauschen (je 72 Personen)“: ein Schnellstart-Button der App mit s = 0,003 in Frage 1 und 0,03 in Frage 2 (Frage 2 zehnmal so stark wie Frage 1), Streuung von t 0,005, Mittelwert von t 0,98, Korrelation r = 0, n = 72 Befragte je Wiederholung (wie bei den angenommenen Beispielwerten) | Randsumme 1,281 (Rechnung), simulierte (B, C)-Häufigkeit 37,2 % (Zufalls-Seed 160102); in 0 von 1000 Wiederholungen mit je 72 simulierten Befragten erreicht die Summe 119/72 | `test_claims.py::test_preset_rauschen` (Band) |
| Gewichtungsfunktion, Beträge 0 / 2400 / 2500, α = 0,88, γ = 0,61 (die von Tversky/Kahneman 1992 an ihre Daten angepassten Werte, zitiert nach Brandstätter u. a. 2006; im Preset „Gewichtung (γ = 0,61)“, die Regler der App stehen sonst bei α = γ = 1, ohne Verzerrung) | V(A) = 871,30, V(B) = 943,16, V(C) = 326,75, V(D) = 320,12: Muster (B, C) | `test_claims.py::test_rdu_werte` (0,01) |
| Gitter γ 0,30 bis 1,50 (Schritt 0,01) × α 0,50 bis 1,20 (Schritt 0,05) = 1815 Zellen | (B, C) in 920, aber (A, D) in 441, (B, D) in 118, (A, C) in 336 (Beträge 0 / 2400 / 2500); Kapazitätsvariante: (B, C) 877, (A, D) 511, (B, D) 287, (A, C) 140. Bei α = 1 gilt (B, C) bei den Beträgen 0 / 2400 / 2500 für γ von 0,30 bis 0,92 (63 von 121 Werten), bei der Kapazitätsvariante bis 0,96 (67 von 121 Werten); bei γ = 1 nie. **Das Modell erklärt auch das umgekehrte Muster, aber bei der entgegengesetzten Verzerrung:** in diesem Gitter liegen alle (B, C)-Zellen bei γ < 1 (920 von 920 und 877 von 877; die Wahrscheinlichkeit 1 % bekommt ein Gewicht über 1 %) und alle (A, D)-Zellen bei γ > 1 (441 von 441 und 511 von 511; 1 % bekommt ein Gewicht unter 1 %), bei jedem α des Gitters; der Inhalt liegt im Vorzeichen von γ − 1. **Die Zählungen gelten für die Gitterbreite dieser Zeile (γ 0,30 bis 1,50, α 0,50 bis 1,20), nicht für die angepassten Werte α = 0,88 und γ = 0,61.** Eine Zelle ist ein Parameterpaar eines selbst gewählten Gitters, keine Häufigkeit von Menschen. Gleichstände zählen als A bzw. D (siehe Methodik), im Gitter 0 | `test_claims.py::test_rdu_gitter` (Band ± 3 Zellen) |
| Zweites Paar (Problem 3 und 4, „sicher, riskanter“) | Dieselbe Familie trifft in 832 der 1815 Zellen zu; bei den Beträgen 0 / 2400 / 2500 liegen alle 832 in den 920 (B, C)-Zellen, bei der Kapazitätsvariante 776 von 832. **Keine unabhängige Prüfung**, die Verzerrung ist dieselbe | `test_claims.py::test_zweites_paar` |
| Rechenfalle | Ohne Glättung der kumulierten Summe 1 − 1e-16 (Glättung: eine kumulierte Summe, die weniger als 1e-12 von 1 abweicht, wird auf genau 1 gesetzt) weichen zwei Formeln des rangabhängigen Werts in 2000 Zufallslotterien (Zufalls-Seed 160106) um bis zu 4,8e-5 ab, mit Glättung um höchstens 1e-14. Die frühere Messung mit anderen Lotterien fand bis zu 0,111; die Größe der Abweichung hängt an den Lotterien | `test_claims.py::test_rechenfalle` |
| CVaR der Gewinne (1000 Niveaus ε = 0,001 bis 1,000, in Brüchen) | Beträge 0 / 2400 / 2500: (A, C) 90, (B, D) 249, (B, C) 0, (A, D) 0, Gleichstand 661; Kapazitätsvariante: (A, C) 40, (B, D) 299, Gleichstand 661. Das Allais-Muster erklärt dieser CVaR in **0 der 339 Niveaus ohne Gleichstand**. Die 661 Gleichstände sind 660 Niveaus ε ≤ 0,66 (dort haben C und D beide mindestens 66 % Masse auf x0, Frage 2 ist gleich bewertet) und ein weiteres Niveau, auf dem beide Fragen gleiche Werte ergeben: ε = 0,91 bei 0 / 2400 / 2500 (A = B = 2400, C = D = 60000/91) und ε = 0,96 bei der Kapazitätsvariante (A = B = 190, C = D = −75/8). Gleichstände zählen in keinem Muster | `test_claims.py::test_cvar` |
| Ellsberg: ein Prior | A vor B genau bei p_B < 1/3, D vor C genau bei p_B > 1/3; Zeilensumme 0 für jeden Prior. Raster p_B = k/3000, k = 0 bis 2000: beide Wahlen **0 von 2001**, nur A vor B 1000, nur D vor C 1000, bei 1/3 Gleichwertigkeit | `test_claims.py::test_ellsberg_prior` |
| Ellsberg: Prior-Mengen | Maxmin (schlechtester Prior in [0, 2/3]): A = 1/3, B = 0, C = 1/3, D = 2/3, beide Wahlen erklärt. α-Maxmin: beide Wahlen genau für α > 1/2 (50 von 101 Werten k/100). Maxmin über [l, u]: genau bei l < 1/3 < u (900 von 1891 Intervallen im Raster k/90, 47,6 %; im Kontinuum die Hälfte der Fläche) | `test_claims.py::test_ellsberg_mengen` |
| Kapazitätsfall mit Spanne (ausgedacht) | Ein Prior wählt G genau bei P(hoch) > 13/30 ≈ 0,4333. Maxmin über [l, u] wählt G genau bei l > 13/30 (1891 von 1891 Intervallen im Raster 1/60); in 884 von 1891 liegt 13/30 im Innern: Maxmin wählt K, obwohl ein Teil der Priors G wählen würde | `test_claims.py::test_kapazitaet_spanne` |

## Befunde und Korrekturen gegenüber ersten Annahmen

- **82 % und 83 % bei je 72 Personen sind angenommene Beispielwerte**, keine Messung und keine Zuschreibung an eine Arbeit. Antworten dieselben 72 Personen beide Fragen, wäre (B, C) mindestens 47/72 = 65,3 % (P(B) + P(C) − 1); die Rechnung steht auch im Verdikt von Experiment 3 der App.
- **Zählungen aus dem eigenen Zufallsstrom:** die frühere Messung zählte mit einem anderen Zufallsstrom (29 674 statt hier 29 643 für (B, D) bei 1 Mio. normierten Vektoren); beide liegen im Band um 29 412. Die Zahlen der README sind die Zahlen des SplitMix64-Stroms mit Zufalls-Seed 160102.
- **ρ_A bei den K/T-Beträgen** (4107,8 GE) kam erst bei der Auswertung hinzu; zuerst war nur die Kapazitätsvariante (1183,8 GE) gerechnet.
- **Zweites Paar:** die erste Annahme war, alle 832 Zellen lägen unter den 920 (B, C)-Zellen. Das gilt für die Beträge 0 / 2400 / 2500; bei der Kapazitätsvariante (Standard der App) liegen 776 von 832 darin, weil das zweite Paar feste Beträge hat und von der Betragswahl oben unabhängig ist.
- **Rechenfalle:** die Abweichung ohne Glättung hängt an den Lotterien (4,8e-5 hier, 0,111 in der früheren Messung); die Aussage „ohne Glättung weichen die Wege voneinander ab, mit Glättung nicht“ bleibt.
- **Preset-Namen und Reglerumfang:** die Betragssätze sind Presets (Beträge als Eingabefelder im Hauptbereich), nicht eine eigene Auswahl; der CVaR steht als Zählung im Expander von Experiment 4, nicht als eigenes Experiment.
- **„Keine Prospect-Theory-Demo“:** Experiment 4 bleibt bei Gewichtung ohne Referenzpunkt, Verlustaversion und Parameterschätzung.

## Ehrliche Grenzen

- **Keine Messung an Menschen.** Die Häufigkeit des Musters ist nicht Gegenstand der Demo; sie stützt sich auf keine Studie dazu.
- Die Aussagen gelten für **diese Struktur** (33 / 66 / 1 %, drei Ergebnisse) und diese Beträge, nicht für jede Lotterie: schon q = 33 % statt 34 % öffnet ein Fenster (nur nach unten: bei q = 35 % gibt es keins; bleibt die gemeinsame Konsequenz erhalten, gilt die Unmöglichkeit für jede Struktur mit a + b + c = 1).
- Das **Rauschmodell** (Median 0, gleiche Population) ist eine Annahme; die Schranke 1/4 des gemeinsamen Musters hängt an der Unabhängigkeit der Fehler (r = 0,99: 0,4775) und an gleicher Streuung in beiden Fragen (im Preset „Rauschen (je 72 Personen)“ mit zehnfacher Streuung in Frage 2, s = 0,003 und 0,03, liegt die simulierte Häufigkeit bei 37,2 %; die Schranke 1/4 gilt nur für gleiche Streuung).
- Die **Gewichtungsfunktion** ist eine vereinfachte Fassung nach Tversky/Kahneman 1992: kein Referenzpunkt außer x0, keine Verlustaversion, keine Schätzung von Parametern. α = 0,88 und γ = 0,61 sind die dort angepassten Werte (zitiert nach Brandstätter u. a. 2006); sie stehen nur im Preset „Gewichtung (γ = 0,61)“, und die Zählung 877 / 511 gilt für die Gitterbreite der Zeile im Befund, nicht für diese Parameter.
- **Maxmin** bewertet immer mit dem schlechtesten Prior; liegt die bekannte Vergleichswahrscheinlichkeit im Intervall, sagt es nie eine Vorliebe für die unbekannte voraus. In Experimenten von Kocher, Lahno und Trautmann (Diskussionspapier 2015) war bei reinem Gewinn und reinem Verlust, je mit kleiner und mittlerer Wahrscheinlichkeit, jeweils eine Mehrheit nahezu neutral; bei den deutlich Abweichenden überwog das Meiden der unbekannten Wette bei Gewinnen mit mittlerer und bei Verlusten mit kleiner Wahrscheinlichkeit, in den beiden anderen Fällen das Vorziehen. Andere Ambiguitätsmodelle (glatte Modelle, Variational Preferences) sind nicht gerechnet.
- Der **CVaR** der Gewinne erklärt das Muster in keinem Niveau ohne Gleichstand; in den 660 Niveaus ε ≤ 0,66 ist er in Frage 2 indifferent (beide Lotterien haben mindestens 66 % Masse auf dem schlechtesten Ergebnis; das 661. Gleichstandsniveau steht im Befund), widerspricht dem Muster also nicht, erklärt es aber auch nicht. Gemessen nur für diese Definition und diese Lotterien; andere Risikomaße und die Mischung mit dem Mittel sind nicht gerechnet.
- Das Ellsberg-Original ist nicht selbst gelesen; die Urne und das bekannte Muster stehen nach Gilboa/Marinacci. Einen Anteil der Befragten nennt diese Demo nicht.
- Die Originale sind nicht selbst gelesen (siehe Quellen). Die K/T-Beträge sind eine Variante des Allais-Beispiels mit kleineren Beträgen; bei Allais stehen 100 und 500 Millionen (zitiert nach Brandstätter u. a. 2006).

## Verifikation

- **Handwerte** (Brüche): `tests/test_allais.py` (Erwartungswerte, Zeilen, Schwelle, Tabelle t → Muster, Strukturbruch, Common-Ratio, Randfälle).
- **Orakel** (`tests/test_oracle_erwartungsnutzen_grenze.py`): Zeilensumme gegen die Auswertung echter Nutzenfunktionen (`math.exp`, Potenz); Schwelle gegen LP und Gitter; ρ_A gegen die Gleichung; Orthantformel gegen `scipy.stats.multivariate_normal` gegen Simulation; Randsumme je Person gegen eine schiefe Gammaverteilung; Überschreitungswahrscheinlichkeit exakt gegen `scipy.stats.binom`; rangabhängiger Wert gegen die zweite Formel (Choquet, aufsteigend); Maxmin gegen die Minimierung über ein Prior-Raster; α-Maxmin gegen die Handformel.
- **Eigenschaften** (`tests/test_eigenschaften_erwartungsnutzen_grenze.py`): positive affine Transformation von u, Skalieren und Verschieben der Beträge, Zeilensumme null in Zufallsstrukturen, Monotonie des Fensters in q, Randsumme höchstens 3/2 und genau 1, (B, C) wächst mit r, Seed-Treue, W kürzt sich bei Ellsberg.
- **Claims:** `tests/test_claims.py` (die Zahlen der Befunde-Tabelle, Spalte „Beleg“; „exakt“ nur für Brüche, Neu-Rechnungen als Band).
- **Oberfläche:** AppTest (jeder Button, jeder Regler am Minimum und Maximum, jedes Preset), Layout (Schnellstart in der Seitenleiste, fester Kopf, aktives Preset hervorgehoben, jeder Regler in `SETTING_SPECS`), Footer, Laufzeit-Importe, Zufallsstrom.
- **Linux:** `tools/demo_linux_check.py` (Docker, im Website-Repo); ein Ergebnis ist in dieser README nicht festgehalten.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Canary |
| `.gitignore` | venv, Caches, Streamlit-Secrets |
| `.streamlit/config.toml` | Streamlit-Einstellungen (keine Nutzungsstatistik) |
| `app.py` | Streamlit-App (Gerüst nach DEMO-PLAYBOOK §2): Paar von Lotterien, Kernfragen, fünf Experimente, Annahmen, Formeln |
| `egr_allais.py` | Kern: Lotterien, Zeilen, Schwelle, Fenster, LP-Spielraum, Nutzenfamilien, Zufallsvektoren, CVaR |
| `egr_noise.py` | Antwortrauschen: Randhäufigkeiten, Simulation, Orthantformel, Überschreitungswahrscheinlichkeit |
| `egr_rdu.py` | Rangabhängiger Wert, Gitter, zweites Paar, zweite Formel |
| `egr_ambiguity.py` | Ellsberg-Urne, Prior-Mengen, Maxmin und α-Maxmin, Kapazitätsfall mit Spanne |
| `egr_rng.py` | SplitMix64 (Kopie der geprüften Vorlage des Website-Repos, mit `u64_array`) |
| `egr_rngvec.py` | Vektorisierte, plattformfeste Gleichverteilte und Normalzahlen |
| `egr_constants.py` | Presets, Reglerauswahl, Farben |
| `egr_evaluation.py` | Kennzahlen der Experimente, Verdikte, Formatierung |
| `egr_layout.py` | Fester Kopf (Stylesheet) |
| `egr_presets.py` | Permalink (Begrenzen), Presets (Schnellstart in der Seitenleiste, aktives Preset hervorgehoben), Zufalls-Seed-Button |
| `egr_visualization.py` | Plotly-Abbildungen (Achsen gesperrt) |
| `requirements-dev.txt` | Laufzeit plus pytest |
| `requirements.txt` | Laufzeit-Bibliotheken (ungepinnt) |
| `tests/` | Handwerte, Orakel, Eigenschaften, Claims, Verdikte, Presets, Layout, AppTest-Smoke-Test, Footer, Laufzeit-Importe, Zufallsstrom |

## Bewusst nicht umgesetzt

- Keine Prospect-Theory-Demo: kein Referenzpunkt, keine Verlustaversion, keine Schätzung von Parametern, keine Replikationsauswertung.
- Keine Zwei-Urnen-Fassung von Ellsberg und keine weiteren Paradoxa; keine glatten Ambiguitätsmodelle.
- Kein Minimax-Regret nach Savage. „Regret“ meint im übrigen Bestand ex-post-Mehrkosten gegen ein Orakel, nicht dieses Kriterium; hier kommt das Wort nicht vor.
- Kein PDF-Export und keine eingefrorenen Messreihen (alles rechnet live).
- Mehrere Attribute unter Risiko, Verfahrenswahl und weitere Fragen der Entscheidungsanalyse: eigene Demos, hier nur Verweis ([`attribute-risiko-demo`](https://github.com/sebastian-hanisch/attribute-risiko-demo), [`entscheidung-verfahrenswahl-demo`](https://github.com/sebastian-hanisch/entscheidung-verfahrenswahl-demo)). „Paradox“ meint hier nur das Paradox der Erwartungsnutzen-Theorie, nicht die Unmöglichkeitssätze der Sozialwahl.
- Wann die Entscheidung bei unsicherer Wahrscheinlichkeit kippt, behandelt [`kipp-schwelle-demo`](https://github.com/sebastian-hanisch/kipp-schwelle-demo); die Schwelle 13/30 steht hier nur als Beispiel für Prior-Mengen.

## Quellen

Gelesen:

- R. A. Briggs, *Normative Theories of Rational Choice: Expected Utility*, [Stanford Encyclopedia of Philosophy, Abschnitt 3.2.2](https://plato.stanford.edu/entries/rationality-normative-utility/): die Paradoxa von Allais und Ellsberg.
- T. Sarver, Folien [*Puzzles and Paradoxes for Expected Utility*](https://sites.duke.edu/toddsarver/files/2024/01/1-Puzzles-for-Expected-Utilityhandout.pdf) (Duke University): die beiden Fragen mit 0 / 2400 / 2500, das Beispiel mit diesen Beträgen nach Kahneman/Tversky (1979).
- T. Sarver, Folien [*Responses to Puzzles*](https://sites.duke.edu/toddsarver/files/2021/07/2-Responses-to-Puzzles.pdf) (Duke University): die Behandlung durch Kahneman/Tversky (1979).
- E. Brandstätter, G. Gigerenzer, R. Hertwig (2006): *The Priority Heuristic*, Psychological Review 113, 409–432, [freie Fassung](https://library.mpib-berlin.mpg.de/ft/eb/EB_Priority_2006.pdf): Problem 3 und 4; Gewichtungsfunktion und Parameter von Tversky/Kahneman (1992); Zahlen des Allais-Beispiels.
- O. Peters u. a. (2020): *What are we weighting for?*, [arXiv:2005.00056](https://arxiv.org/abs/2005.00056): Form der Gewichtungsfunktion.
- I. Gilboa, M. Marinacci: *Ambiguity and the Bayesian Paradigm*, [IGIER-Arbeitspapier 379](https://igier.unibocconi.eu/sites/default/files/media/publication/379.pdf): Ellsberg-Urne (2.3), Maxmin (3.3).
- M. G. Kocher, A. M. Lahno, S. T. Trautmann: *Ambiguity aversion is the exception*, [Münchner Diskussionspapier 2015-2](https://doi.org/10.5282/ubm/epub.23817).

Nicht selbst gelesen und nur danach zitiert: Allais (1953), Ellsberg (1961), Gilboa und Schmeidler (1989), Kahneman und Tversky (1979), Tversky und Kahneman (1992).

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Die Suite hat 148 Tests (gemessen mit `pytest --collect-only`; die AppTest-Läufe brauchen etwa eine Minute).

Gebaut mit Streamlit, Plotly, NumPy, SciPy und pandas.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zur Reihe: [Entscheidungsanalyse: Information, Risiko, Grenzen](https://sebastianhanisch.net/konzepte-entscheidungsanalyse.html).

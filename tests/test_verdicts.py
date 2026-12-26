"""Verdikte an von Hand gesetzten Werten (DEMO-PLAYBOOK §12, §11a Punkt 7): jede Zahl im Text, jede Art, und je Preset die erwartete Verdikt-Zeile."""

from fractions import Fraction as Fr

import egr_constants as C
import egr_evaluation as ev


def _e1(bc=0, ad=0, summe=(0, 0, 0), n=1000):
    return {
        "tstar": Fr(33, 34), "summe": summe, "rho_a": 1183.8, "nvec": n, "n_fam": 1400,
        "normiert": {"BC": bc, "AD": ad, "BD": 5, "AC": 5, "Gleichstand": 0}, "unnormiert": {"BC": 0, "AD": 0, "BD": 5, "AC": 5, "Gleichstand": 0},
        "fam": {"BC": 0, "AD": 0, "BD": 700, "AC": 700, "Gleichstand": 0},
    }


def test_verdict_exp1_success_nennt_zaehleinheiten_und_schwelle():
    kind, text = ev.verdict_exp1(_e1(n=1000000), (-100, 190, 200))
    assert kind == "success"
    assert "Zeilensumme 0 in Brüchen" in text and "in 0 von 1 000 000 normierten Vektoren" in text and "0 von 1400 Funktionen" in text
    assert "t* = 33/34 (≈ 0,9706)" in text and "ρ_A = 1183,8 GE" in text and "über die Häufigkeit des Musters bei Menschen sagt es nichts" in text
    assert "als Erwartungsnutzen erklärt kein Nutzenvektor (B, C) oder (A, D)" in text and "nur für den Erwartungsnutzen" in text


def test_verdict_exp1_warnt_bei_gezaehltem_muster_oder_nichtnuller_summe():
    assert ev.verdict_exp1(_e1(bc=1), (-100, 190, 200))[0] == "warning"
    assert ev.verdict_exp1(_e1(summe=(0, Fr(1, 100), 0)), (-100, 190, 200))[0] == "warning"
    r = _e1()
    r["tstar"] = None
    assert ev.verdict_exp1(r, (0, 0, 1))[0] == "warning"
    r = _e1()
    r["rho_a"] = None
    assert "ρ_A" not in ev.verdict_exp1(r, (0, 100, 100))[1]


def _e2(laenge, q=Fr(34, 100), eps=0.0):
    return {"laenge": laenge, "q": q, "exakt": Fr(34, 100), "eps": eps}


def test_verdict_exp2_ohne_fenster_und_mit_fenster():
    kind, text = ev.verdict_exp2(_e2(Fr(0)))
    assert "nur für q ≥ 1 − c" in text
    assert kind == "success" and "q = 34 %: kein Fenster" in text and "Bei q ≥ 1 − c = 34 % ist das Fenster leer" in text and "-0" not in text
    kind, text = ev.verdict_exp2(_e2(Fr(33, 2278), Fr(335, 1000), 0.0024))
    assert kind == "warning" and "q = 33,5 % liegt unter 1 − c = 34 %" in text and "1,45 %" in text and "erklärt (B, C)“ falsch" in text and "0,0024" in text


def test_verdict_exp2_je_preset_die_erwartete_zeile():
    p = C.PRESETS["Struktur gebrochen (q = 33 %)"]
    r = ev.exp2((-100, 190, 200), 33, 1, p["e2_q"], p["e2_t"])
    kind, text = ev.verdict_exp2(r)
    assert kind == "warning" and "2,94 %" in text and "kein Nutzenwert erklärt" not in text
    assert r["muster"] == "BC"                                                  # t = 0,985 liegt im Fenster
    r = ev.exp2((-100, 190, 200), 33, 1, 34.0, 0.985)
    assert ev.verdict_exp2(r)[0] == "success" and r["muster"] == "BD"


def _e3(gleich, summe, uber=0):
    return {"gleich": gleich, "summe": summe, "sim_bc": 0.221, "orthant": 0.25, "se": 0.0631, "ueber_kt": uber, "wiederholungen": 1000, "n": 72}


def test_verdict_exp3_gleiches_und_ungleiches_rauschen():
    kind, text = ev.verdict_exp3(_e3(True, 1.0))
    assert kind == "info" and "genau 1" in text and "höchstens 25,0 %" in text and "119/72 = 1,653" in text and "2,4 Standardfehler über 3/2" in text
    assert "In 0 von 1 000 Wiederholungen mit je 72" in text and "Angenommene Beispielwerte" in text and "keine Messung an Menschen" in text
    assert "zweier unabhängiger Stichproben" in text and "mindestens 47/72 = 65,3 %" in text and "61 %" not in text and "Kahneman" not in text
    kind, text = ev.verdict_exp3(_e3(False, 1.281, 3))
    assert "Ungleiches Rauschen" in text and "1,281" in text and "3/2 die Obergrenze" in text and "Orthantformel" not in text and "In 3 von 1 000" in text


def test_preset_rauschen_meldet_ungleiches_rauschen_und_der_standard_gleiches():
    p = C.PRESETS["Rauschen (je 72 Personen)"]
    r = ev.exp3(C.DEFAULT_SEED, 33, 1, p["e3_tmean"], p["e3_tsd"], p["e3_s"], p["e3_ratio"], 0.0, 72)
    assert "Ungleiches Rauschen" in ev.verdict_exp3(r)[1]
    r = ev.exp3(C.DEFAULT_SEED, 33, 1, 0.98, 0.01, 0.01, 1.0, 0.0, 72)
    assert "Gleiches symmetrisches Rauschen" in ev.verdict_exp3(r)[1]


def test_verdict_exp4_nennt_beide_zaehlungen():
    r = {"zaehl": {"BC": 920, "AD": 441, "BD": 118, "AC": 336}, "sr": 832, "sr_in_bc": 832}
    kind, text = ev.verdict_exp4(r)
    assert kind == "info" and "in 920 von 1815 Parameterzellen" in text and "(A, D) in 441" in text and "trifft in 832 Zellen zu, davon liegen 832 in (B, C)-Zellen" in text
    assert "an ihre Daten anpassten" in text and "nicht für diese beiden Werte" in text and "keine unabhängige Prüfung" in text
    assert "Voreinstellung" not in text and "γ von" not in text                                  # ohne Bereiche im Ergebnis kein Bereichssatz
    r["g_bc"], r["g_ad"] = (0.3, 0.99), (1.02, 1.5)
    text = ev.verdict_exp4(r)[1]
    assert "(B, C) kommt bei γ von 0,30 bis 0,99 vor, (A, D) bei γ von 1,02 bis 1,50: das ist die entgegengesetzte Verzerrung" in text


def test_verdict_exp5_urne_und_kapazitaet():
    r = {"prior": {"beide": 0, "n": 2001}, "intervalle": (900, 1891), "alpha_ks": list(range(51, 101))}
    kind, text = ev.verdict_exp5_urne(r)
    assert "0 von 2 001 Priors" in text and "900 von 1 891 Intervallen" in text and "50 von 101 Werten" in text and "Kocher, Lahno und Trautmann" in text and "nie eine Vorliebe" in text
    kind, text = ev.verdict_exp5_kap({"zaehl": {"regel_ok": 1891, "alle": 1891, "innen": 884}})
    assert "13/30 ≈ 0,433" in text and "1 891 von 1 891" in text and "884 von 1 891" in text and "ausgedachter Kapazitätsfall" in text


def test_kernfragen_je_zweig():
    kind, text = ev.kernfrage_1(_e1(n=1000000))
    assert kind == "success" and "0 von 1 000 000 Vektoren und 0 von 1400 Funktionen" in text
    assert ev.kernfrage_1(_e1(bc=2))[0] == "warning"
    kind, text = ev.kernfrage_2(_e2(Fr(33, 2278), Fr(335, 1000)), {"summe": 1.0})
    assert "Schon bei q = 33,5 %" in text and "1,45 %" in text and "genau 1" in text
    kind, text = ev.kernfrage_3({"zaehl": {"BC": 920, "AD": 441}})
    assert "920 von 1815" in text and "(A, D) in 441" in text


def test_formatierung():
    assert ev.de(1.5, 1) == "1,5" and ev.pct(0.25, 1) == "25,0 %" and ev.bruch(Fr(33, 34)) == "33/34" and ev.bruch(Fr(2)) == "2"
    assert ev.ganzzahl(1000000) == "1 000 000" and ev.nichtneg(-0.0) == 0.0 and str(ev.nichtneg(-0.0)) == "0.0"
    assert ev.lot_text([(200, Fr(33, 100)), (190, Fr(66, 100)), (-100, Fr(1, 100))]) == "33 % → 200, 66 % → 190, 1 % → −100"
    assert ev.lot_text([(0, Fr(0)), (5, Fr(1))]) == "100 % → 5"

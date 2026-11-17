"""Randfälle der Oberfläche und der Auswertung (DEMO-PLAYBOOK §3: ein Fall ohne Effekt, Regler am Rand)."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

import egr_evaluation as ev

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def _app():
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def test_ungueltige_betraege_zeigen_eine_fehlermeldung_und_keinen_absturz():
    at = _app()
    at.number_input(key="e1_x0").set_value(300).run()
    assert not at.exception and any("x0 ≤ x1 ≤ x2" in e.value for e in at.error)


def test_a_plus_b_ueber_99_zeigt_eine_fehlermeldung():
    at = _app()
    at.slider(key="e1_a").set_value(90).run()
    at.slider(key="e1_b").set_value(30).run()
    assert not at.exception and any("höchstens 99 %" in e.value for e in at.error)


def test_betraege_mit_gleichem_mittleren_und_hoechsten_ergebnis_laufen_durch():
    at = _app()
    at.number_input(key="e1_x1").set_value(200).run()                       # x1 = x2
    assert not at.exception and not at.error
    at.number_input(key="e1_x1").set_value(-100).run()                      # x1 = x0
    assert not at.exception and not at.error


def test_gamma_eins_und_potenzfamilie_laufen():
    at = _app()
    at.radio(key="e1_familie").set_value("Potenz (γ)").run()
    at.slider(key="e1_gamma").set_value(1.0).run()
    assert not at.exception


def test_exp2_ohne_freien_nutzenwert_bei_gleichen_betraegen():
    r = ev.exp2((0, 100, 100), 33, 1, 34.0, 0.98)
    assert r["werte"] is None and r["muster"] is None
    assert ev.exp2((0, 0, 100), 33, 1, 34.0, 0.98)["werte"] is None


def test_exp1_bei_x1_gleich_x2_hat_keinen_wechselpunkt():
    r = ev.exp1((0, 100, 100), 33, 1, "Exponential (ρ)", 500, 2.0, 0.9, 1000, 5)
    assert r["rho_a"] is None and r["summe"] == (0, 0, 0)


def test_urne_mit_vertauschten_grenzen_wird_sortiert_gelesen():
    a = ev.exp5_urne(30, 40, 20, 100, 1)
    b = ev.exp5_urne(30, 20, 40, 100, 1)
    assert a["l"] == b["l"] and a["u"] == b["u"] and a["ab"] == b["ab"] and a["dc"] == b["dc"]
    k = ev.exp5_kapazitaet(30, 40, 20, 100)
    assert k["l"] <= k["u"]


def test_einzelprior_bei_einem_drittel_ist_gleichwertig():
    r = ev.exp5_urne(30, 30, 30, 100, 1)
    assert not r["ein_ab"] and not r["ein_dc"] and not r["ab"] and not r["dc"]

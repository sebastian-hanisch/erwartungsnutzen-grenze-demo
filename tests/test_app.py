"""End-to-end Smoke-Test via Streamlits offiziellem AppTest-Framework: laedt app.py mit den
Standardeinstellungen, klickt jeden Preset-Button und faehrt jeden Slider an seine Grenzen und prueft, dass
kein Python-Fehler auftritt - insbesondere `streamlit.errors.StreamlitDuplicateElementId` (mehrere
st.plotly_chart-Aufrufe ohne eindeutiges key= koennen zufaellig identischen Inhalt rendern und kollidieren)
und `StreamlitAPIException` bei Slidern mit berechneten Grenzen (min == max)."""

import os

from streamlit.testing.v1 import AppTest

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))  # unter Last (parallele Läufe) reichen 180 s nicht immer; Umgebungsvariable zum Anpassen
AUTOPLAY_MARKER = "\u25b6"  # Auto-Play-Buttons (Animation mit sleep) im Smoke-Test auslassen


def _fresh_app() -> AppTest:
    at = AppTest.from_file(APP_PATH)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    return at


def test_app_loads_without_exception():
    _fresh_app()


def test_every_button_click_does_not_raise():
    labels = [b.label for b in _fresh_app().button]
    assert labels, "keine Buttons gefunden"
    for index, label in enumerate(labels):
        if AUTOPLAY_MARKER in label:
            continue
        at = _fresh_app()
        at.button[index].click().run(timeout=TIMEOUT)
        assert not at.exception, (label, [str(e) for e in at.exception])


FREISCHALTEN = {"e1_gamma": ("e1_familie", "Potenz (γ)"), "e1_t": ("e1_familie", "Freier Wert t")}      # Regler, die erst bei einer anderen Auswahl bedienbar sind


def test_every_slider_at_its_min_and_max_does_not_raise():
    labels = [s.label for s in _fresh_app().slider]
    assert labels, "keine Slider gefunden"
    for index, label in enumerate(labels):
        for edge in ("min", "max"):
            at = _fresh_app()
            slider = at.slider[index]
            if slider.key in FREISCHALTEN:
                wahl_key, wahl = FREISCHALTEN[slider.key]
                at.radio(key=wahl_key).set_value(wahl).run(timeout=TIMEOUT)
                slider = at.slider[index]
            value = slider.min if edge == "min" else slider.max
            if isinstance(slider.value, int):
                value = int(value)
            slider.set_value(value).run(timeout=TIMEOUT)
            assert not at.exception, (label, edge, [str(e) for e in at.exception])


def test_every_preset_click_does_not_raise_and_shows_all_experiments():
    import egr_constants as C

    for name in C.PRESETS:
        at = _fresh_app()
        at.sidebar.button(key=f"preset_{name}").click().run(timeout=TIMEOUT)
        assert not at.exception, (name, [str(e) for e in at.exception])
        titel = " ".join(h.value for h in at.subheader)
        assert all(f"Experiment {i}" in titel for i in range(1, 6)), name


def test_lesehilfe_steht_nur_einmal():
    """Die Lesehilfe (Einleitungssatz und Symboltabelle) kommt aus dem erzeugten Block; im Formelteil steht sie nicht noch einmal."""
    at = _fresh_app()
    formeln = next(e for e in at.expander if e.label == "📐 Mathematische Formulierung")
    assert sum(m.value.count("**Lesehilfe.**") for m in at.markdown) == 1
    assert sum(m.value.count("| Symbol | Bedeutung |") for m in formeln.markdown) == 1

"""Permalink (Begrenzen), Presets und Zufalls-Seed-Button (Standardmuster aus dem Demo-Portfolio).

Die Regler der Experimente stehen im Hauptbereich beim Experiment, der Zufalls-Seed in der Seitenleiste; alle stehen in SETTING_SPECS, damit das aktive Preset
(zustandslos: jeder Regler gleich dem Wert des Presets oder dem Standard) beim Ändern eines beliebigen Reglers nicht mehr hervorgehoben ist."""

import random
from dataclasses import dataclass

import streamlit as st

import egr_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    lo: float | None = None
    hi: float | None = None
    options: tuple | None = None


SETTING_SPECS = {
    "seed_input": SettingSpec("seed", int, C.DEFAULT_SEED, 0, C.SEED_MAX),
    "e1_x0": SettingSpec("x0", int, -100, -10000, 10000),
    "e1_x1": SettingSpec("x1", int, 190, -10000, 10000),
    "e1_x2": SettingSpec("x2", int, 200, -10000, 10000),
    "e1_a": SettingSpec("a", int, 33, 1, 90),
    "e1_b": SettingSpec("b", int, 1, 0, 30),
    "e1_familie": SettingSpec("f1", str, C.E1_FAMILIEN[0], options=C.E1_FAMILIEN),
    "e1_rho": SettingSpec("r1", int, 500, options=C.E1_RHO),
    "e1_gamma": SettingSpec("g1", float, 2.0, 0.05, 12.0),
    "e1_t": SettingSpec("t1", float, 0.9, 0.0, 1.0),
    "e1_nvec": SettingSpec("n1", int, 1000000, options=C.E1_NVEC),
    "e2_q": SettingSpec("q2", float, 34.0, 28.0, 40.0),
    "e2_t": SettingSpec("t2", float, 0.98, 0.9, 1.0),
    "e3_tmean": SettingSpec("m3", float, 0.98, 0.9, 1.0),
    "e3_tsd": SettingSpec("d3", float, 0.01, 0.0, 0.05),
    "e3_s": SettingSpec("s3", float, 0.01, options=C.E3_S),
    "e3_ratio": SettingSpec("v3", float, 1.0, options=C.E3_RATIO),
    "e3_r": SettingSpec("k3", float, 0.0, 0.0, 0.99),
    "e3_n": SettingSpec("n3", int, 72, 12, 500),
    "e4_gamma": SettingSpec("g4", float, 1.0, 0.3, 1.5),
    "e4_alpha": SettingSpec("a4", float, 1.0, 0.5, 1.2),
    "e4_paar": SettingSpec("p4", str, C.E4_PAARE[0], options=C.E4_PAARE),
    "e5_wahl": SettingSpec("w5", str, C.E5_WAHL[0], options=C.E5_WAHL),
    "e5_pb": SettingSpec("p5", int, 30, 0, C.E5_K_MAX),
    "e5_l": SettingSpec("l5", int, 0, 0, C.E5_K_MAX),
    "e5_u": SettingSpec("u5", int, C.E5_K_MAX, 0, C.E5_K_MAX),
    "e5_alpha": SettingSpec("h5", int, 100, 0, 100),
    "e5_w": SettingSpec("g5", int, 1, options=C.E5_W),
}
PRESET_KEYS = {k: k for k in SETTING_SPECS}


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def _begrenzen(spec: SettingSpec, value):
    """Wert auf den erlaubten Bereich begrenzen; None, wenn er nicht erlaubt ist (Auswahl) oder nicht lesbar."""
    try:
        value = spec.caster(value)
    except (ValueError, TypeError):
        return None
    if spec.options is not None:
        return value if value in spec.options else None
    if spec.lo is not None:
        value = max(spec.lo, value)
    if spec.hi is not None:
        value = min(spec.hi, value)
    return value


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, auf die Reglergrenzen begrenzt."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            value = _begrenzen(spec, qp[spec.url_param])
            if value is not None:
                st.session_state[state_key] = value
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def apply_preset(name):
    """Alle Regler setzen: der Wert des Presets, sonst der Standard (damit das gewählte Preset hervorgehoben ist)."""
    for state_key, spec in SETTING_SPECS.items():
        st.session_state[state_key] = C.PRESETS[name].get(state_key, spec.default)


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None.

    Zustandslos: verglichen wird jeder Regler aus SETTING_SPECS (ein Preset ohne Eintrag für einen Regler meint dessen Standardwert) mit dem Session State."""
    for name, preset in C.PRESETS.items():
        if all(st.session_state.get(state_key, spec.default) == preset.get(state_key, spec.default) for state_key, spec in SETTING_SPECS.items()):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    if not C.PRESETS:
        return
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )


def randomize_seed():
    st.session_state["seed_input"] = random.randint(0, C.SEED_MAX)

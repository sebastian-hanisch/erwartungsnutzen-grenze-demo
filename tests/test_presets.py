"""Presets: Vollständigkeit, gültige Werte, Standard-Preset = Standardeinstellungen, jedes Preset unterscheidbar."""

import egr_constants as C
import egr_presets as P


def test_every_preset_has_help_and_known_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) <= set(P.SETTING_SPECS), name
        assert C.PRESET_HELP[name]


def test_preset_values_are_inside_the_bounds_or_options():
    for name, preset in C.PRESETS.items():
        for key, value in preset.items():
            spec = P.SETTING_SPECS[key]
            if spec.options is not None:
                assert value in spec.options, (name, key)
            else:
                assert spec.lo <= value <= spec.hi, (name, key)


def test_defaults_are_inside_the_bounds_or_options():
    for key, spec in P.SETTING_SPECS.items():
        if spec.options is not None:
            assert spec.default in spec.options, key
        else:
            assert spec.lo <= spec.default <= spec.hi, key


def test_first_preset_is_the_default_setting():
    assert next(iter(C.PRESETS.values())) == {}


def test_every_preset_differs_from_every_other_in_at_least_one_setting():
    voll = {n: tuple(p.get(k, s.default) for k, s in P.SETTING_SPECS.items()) for n, p in C.PRESETS.items()}
    assert len(set(voll.values())) == len(voll)


def test_preset_keys_are_the_setting_keys():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


def test_url_parameters_are_unique():
    params = [s.url_param for s in P.SETTING_SPECS.values()]
    assert len(params) == len(set(params))


def test_permalink_begrenzen():
    spec = P.SETTING_SPECS["e2_q"]
    assert P._begrenzen(spec, "99") == 40.0 and P._begrenzen(spec, "1") == 28.0 and P._begrenzen(spec, "abc") is None
    spec = P.SETTING_SPECS["e1_nvec"]
    assert P._begrenzen(spec, "1000") == 1000 and P._begrenzen(spec, "123") is None

"""Presets: Vollständigkeit, gültige Werte, Standard-Preset = Standardeinstellungen, Permalink; jedes Preset rechnet die in der Hilfe genannte Zahl."""

import prd_constants as C
import prd_evaluation as ev
import prd_presets as P
import prd_scenario as S


def test_every_preset_has_help_and_all_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_values_are_valid_regler_values():
    for name, preset in C.PRESETS.items():
        assert preset["special"] in C.SPECIALS and preset["fam"] in C.FAMILIES and preset["R"] in C.R_CHOICES, name
        assert C.N_MIN <= preset["n"] <= C.N_MAX and 0 <= preset["seed"] <= C.SEED_MAX, name


def test_default_preset_equals_the_default_settings():
    first = next(iter(C.PRESETS))
    assert ev.Settings(**C.PRESETS[first]) == ev.Settings()
    assert C.PRESETS[first]["special"] == C.DEFAULT_SPECIAL == C.SPECIAL_HAND


def test_setting_specs_cover_every_preset_key():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


def test_permalink_values_are_clamped_or_ignored():
    n = P.SETTING_SPECS["n_slider"]
    assert P.coerce_setting(n, "5000") == C.N_MAX and P.coerce_setting(n, "-3") == C.N_MIN and P.coerce_setting(n, "abc") is None
    fam = P.SETTING_SPECS["fam_select"]
    assert P.coerce_setting(fam, "gegenläufig") == "gegenläufig" and P.coerce_setting(fam, "zufällig") is None
    R = P.SETTING_SPECS["R_radio"]
    assert P.coerce_setting(R, "100") == 100 and P.coerce_setting(R, "1000") is None and P.coerce_setting(R, "3") is None
    seed = P.SETTING_SPECS["seed_input"]
    assert P.coerce_setting(seed, "-1") == 0 and P.coerce_setting(seed, "99999999") == C.SEED_MAX


def test_each_preset_builds_its_instance_and_the_help_numbers_hold():
    sizes = {}
    for name, preset in C.PRESETS.items():
        a = ev.analyse(ev.Settings(**preset))
        sizes[name] = a.size
        assert a.size == len(a.front) >= 1
    assert sizes["Kleinstes Beispiel (H1)"] == 5
    assert sizes["Große Front, alles unterstützt"] == 924       # C(12, 6)
    # die Hilfe nennt die Zahl der Frontpunkte der konstruierten Familie
    assert "924" in C.PRESET_HELP["Große Front, alles unterstützt"]
    assert S.effective_n(C.SPECIAL_CONSTRUCT, 12) == 12


def test_the_seeds_0_to_99_are_the_frozen_instances():
    """Zufalls-Seed = Instanznummer: die Preset-Instanz „gegenläufig, R = 100, n = 12, Zufalls-Seed 0“ ist die erste der eingefrorenen Messreihe."""
    a = ev.analyse(ev.Settings(special=C.SPECIAL_RANDOM, fam="gegenläufig", R=100, n=12, seed=0))
    assert a.size == ev.load_frozen()["cells"][ev.cell_key("gegenläufig", 100, 12)]["F"][0]

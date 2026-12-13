"""App-Tests mit Streamlits AppTest: Standardlauf, jedes Preset (mit dem erwarteten Verdikt), jede Ansicht, die Regler an ihren Grenzen, der Permalink.

Es wird nichts gemessen, was von Rechner oder Last abhängt (keine Laufzeit); die Zahlen im Verdikt kommen aus der Rechnung und werden gegen von Hand gesetzte Werte
(H1: 5 Punkte, 3 Ecken, 5 Aufrufe; konstruierte Familie n = 12: C(12, 6) = 924 Punkte) oder gegen die Analyse selbst geprüft."""

import os
from itertools import product
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

import prd_constants as C
import prd_evaluation as ev

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))


def fresh(query=None) -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)
    if query:
        at.query_params.update(query)
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def boxes(at) -> list[str]:
    return [e.value for e in list(at.info) + list(at.success) + list(at.warning)]


def settle(at):
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    return at


def test_default_loads_and_shows_the_h1_verdict():
    at = fresh()
    assert not at.error
    assert "Von 5 Frontpunkten findet keine Gewichtung 2 (0,40); 3 Ecken, dichotomisch 5 Aufrufe." in boxes(at)
    assert any("✅ Kontrolle" in c.value for c in at.caption)
    assert at.sidebar.selectbox(key="special_select").value == C.SPECIAL_HAND


def test_the_page_follows_the_playbook_order_and_has_the_required_parts():
    at = fresh()
    heads = [s.value for s in at.subheader]
    assert len(heads) == 5 and all(h.startswith("🔬 Experiment") for h in heads[:4]) and heads[4] == "🚧 Wo die Annahmen enden"
    assert [e.label for e in at.expander] == ["💬 In einfachen Worten", "So funktioniert die Pareto-DP", "📐 Mathematische Formulierung"]
    assert "erfunden" in at.markdown[0].value and "keine Beratung" in at.markdown[0].value


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_every_preset_runs_and_shows_its_verdict(name):
    at = fresh()
    at.sidebar.button(key=f"preset_{name}").click()
    settle(at)
    a = ev.analyse(ev.Settings(**C.PRESETS[name]))
    assert ev.verdict_gewichtssumme(a.size, a.corners, a.edge, len(a.calls))[1] in boxes(at)
    if name == "Große Front, alles unterstützt":
        assert any(t.startswith("Alle 924 Frontpunkte sind unterstützt, aber nur 2 sind Ecken") for t in boxes(at))
    if name == "Kleinstes Beispiel (H1)":
        assert (a.size, a.corners, a.unsupported) == (5, 3, 2)


def test_gleichstaende_preset_shows_ties_in_the_live_count():
    at = fresh()
    at.sidebar.button(key="preset_Gleichstände").click()
    settle(at)
    texts = boxes(at)
    assert any("Lösungen je Vektor" in t or "kein Gleichstand" in t for t in texts)


@pytest.mark.parametrize("fam,R,n", [(f, r, nn) for f, r, nn in product(C.FAMILIES, C.R_CHOICES, (C.N_MIN, C.N_MAX))])
def test_random_instances_at_the_n_edges(fam, R, n):
    at = fresh()
    at.sidebar.selectbox(key="special_select").set_value(C.SPECIAL_RANDOM).run()
    at.sidebar.selectbox(key="fam_select").set_value(fam).run()
    at.sidebar.radio(key="R_radio").set_value(R).run()
    at.sidebar.slider(key="n_slider").set_value(n)
    settle(at)
    a = ev.analyse(ev.Settings(special=C.SPECIAL_RANDOM, fam=fam, R=R, n=n, seed=0))
    assert ev.verdict_gewichtssumme(a.size, a.corners, a.edge, len(a.calls))[1] in boxes(at)


@pytest.mark.parametrize("n,expected", [(C.N_MIN, 6), (6, 20), (C.N_MAX, 12870)])   # C(4, 2), C(6, 3), C(16, 8)
def test_constructed_family_is_capped_at_16_and_has_the_binomial_front(n, expected):
    at = fresh()
    at.sidebar.selectbox(key="special_select").set_value(C.SPECIAL_CONSTRUCT).run()
    at.sidebar.slider(key="n_slider").set_value(n)
    settle(at)
    assert any(f"Alle {ev.fmt_int(expected)} Frontpunkte sind unterstützt, aber nur 2 sind Ecken" in t for t in boxes(at))
    assert any(m.label == "Punkte der Front" and m.value == ev.fmt_int(expected) for m in at.metric)


def test_seed_edges_and_the_dice_button():
    at = fresh()
    at.sidebar.selectbox(key="special_select").set_value(C.SPECIAL_RANDOM).run()
    for seed in (0, C.SEED_MAX):
        at.sidebar.number_input(key="seed_input").set_value(seed)
        settle(at)
    before = at.sidebar.number_input(key="seed_input").value
    at.sidebar.button[-1].click()
    settle(at)
    assert 0 <= at.sidebar.number_input(key="seed_input").value <= C.SEED_MAX and before == C.SEED_MAX


def test_hand_and_construction_say_which_controls_do_not_apply():
    at = fresh()
    assert any("Handbeispiel: n, Zufalls-Seed und Neuwürfeln gelten nicht" in c.value for c in at.sidebar.caption)
    # Gegenprobe: n und Zufalls-Seed ändern am Handbeispiel nichts (gleiche Zahlen), an der Zufallsinstanz schon
    before = [(m.label, m.value) for m in at.metric]
    at.sidebar.slider(key="n_slider").set_value(30)
    at.sidebar.number_input(key="seed_input").set_value(5)
    settle(at)
    assert [(m.label, m.value) for m in at.metric][:4] == before[:4]
    at.sidebar.selectbox(key="special_select").set_value(C.SPECIAL_CONSTRUCT).run()
    assert any("Konstruierte Familie: gerechnet wird mit n = 16" in c.value for c in at.sidebar.caption)
    at.sidebar.selectbox(key="special_select").set_value(C.SPECIAL_RANDOM).run()
    assert not any("gelten nicht" in c.value for c in at.sidebar.caption)


def test_local_controls_at_their_edges():
    at = fresh()
    at.sidebar.selectbox(key="special_select").set_value(C.SPECIAL_RANDOM).run()
    at.sidebar.selectbox(key="fam_select").set_value("gleichläufig").run()
    for label, key in (("lam", "lam_slider"),):
        for v in (1, 99):
            at.slider(key=key).set_value(v)
            settle(at)
    # Liste nach Gegenstand Nr.: kleinster und größter Schritt (der Regler hat wegen der von n abhängigen Grenze keinen Schlüssel)
    step = [s for s in at.slider if s.label.startswith("Liste nach Gegenstand")][0]
    for v in (step.min, step.max):
        step.set_value(int(v))
        settle(at)
    for v in (4, 16):
        at.select_slider(key="n_konstr").set_value(v)
        settle(at)
    for choice in at.radio(key="stoerung").options:
        at.radio(key="stoerung").set_value(choice)
        settle(at)


def test_permalink_sets_the_regler_and_ignores_bad_values():
    at = fresh({"fall": C.SPECIAL_RANDOM, "fam": "unkorreliert", "R": "10", "n": "30", "seed": "7"})
    assert at.sidebar.selectbox(key="fam_select").value == "unkorreliert"
    assert at.sidebar.radio(key="R_radio").value == 10 and at.sidebar.slider(key="n_slider").value == 30
    bad = fresh({"fall": "unbekannt", "fam": "x", "R": "5", "n": "99999", "seed": "-4"})
    assert bad.sidebar.selectbox(key="special_select").value == C.SPECIAL_HAND and bad.sidebar.radio(key="R_radio").value == C.DEFAULT_R
    assert bad.sidebar.slider(key="n_slider").value == C.N_MAX and bad.sidebar.number_input(key="seed_input").value == 0


def test_corrupt_front_is_caught_by_the_enumeration_check():
    a = ev.analyse(ev.Settings(special=C.SPECIAL_RANDOM, fam="gegenläufig", R=10, n=10, seed=3))
    assert ev.check_against_enumeration(a.inst, a.front)
    broken = a.front.copy()
    broken[len(broken) // 2, 0] += 1
    assert not ev.check_against_enumeration(a.inst, broken)
    assert not ev.check_against_enumeration(a.inst, np.delete(a.front, 0, axis=0))


def test_page_text_is_free_of_forbidden_words():
    at = fresh()
    text = " ".join(m.value for m in at.markdown) + " ".join(c.value for c in at.caption)
    for word in ("trägt", "tragen", "Schwanz", "läuft lokal", "Saatwert", "Tschebyschow"):
        assert word not in text, word

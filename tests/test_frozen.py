"""Eingefrorene Messreihen (prd_frozen.json): Form, innere Widersprüche, Stichprobe gegen Neu-Rechnen, Kontrollblock.

Das vollständige Neu-Rechnen (`tools/prd_make_tables.py --check`, einige Minuten) gehört nicht in die Suite; die Stichprobe (`--check --quick`, rund 15 Sekunden) schon.
Die Zahlen sind ganze Zahlen aus exakter Rechnung und auf jeder Plattform gleich (kein Band nötig)."""

import importlib.util
import json
import sys
from math import comb, sqrt
from pathlib import Path

import numpy as np
import pytest

import prd_constants as C
import prd_evaluation as ev
import prd_scenario as S

ROOT = Path(__file__).resolve().parent.parent
CELLS = [(f, R) for f in C.FAMILIES for R in C.R_CHOICES]


def _tool():
    spec = importlib.util.spec_from_file_location("prd_make_tables", ROOT / "tools" / "prd_make_tables.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["prd_make_tables"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_shape_of_the_file():
    fr = ev.load_frozen()
    assert set(fr) == {"cells", "check", "ties", "construct", "meta"}
    assert len(fr["cells"]) == len(CELLS) * len(C.FROZEN_N) == 54
    assert len(fr["check"]) == len(CELLS) * len([n for n in C.FROZEN_N if n <= 50]) == 42
    assert len(fr["ties"]) == len(CELLS) * len(C.TIES_N) == 12
    for block in ("cells", "check"):
        for key, rows in fr[block].items():
            assert set(rows) == {"F", "E", "K", "C"} and all(len(v) == C.FROZEN_INSTANCES for v in rows.values()), key
    for rows in fr["ties"].values():
        assert set(rows) == {"nv", "ns", "nm"} and all(len(v) == 100 for v in rows.values())
    assert fr["meta"]["instanzen"] == C.FROZEN_INSTANCES == 100


def test_rows_are_internally_consistent():
    for block in ("cells", "check"):
        for key, rows in ev.load_frozen()[block].items():
            F, E, K, Cc = (np.array(rows[k]) for k in "FEKC")
            n = int(key.split("|")[2])
            assert np.all(F >= 1) and np.all(E >= 1) and np.all(E + K <= F), key
            assert np.all(E <= F) and np.all(E <= n + 1), key
            assert np.all(Cc == np.where(E == 1, 2, 2 * E - 1)), key           # Aufrufe der dichotomischen Suche: 2E − 1 (E = 1: 2)
            R = int(key.split("|")[1])
            assert np.all(F <= R * n + 1), key                                # grobe Schranke: Summe der Ziele höchstens R·n, die Front hat höchstens R·n + 1 Punkte
    for key, rows in ev.load_frozen()["ties"].items():
        nv, ns, nm = (np.array(rows[k]) for k in ("nv", "ns", "nm"))
        assert np.all(nv >= 1) and np.all(ns >= nv) and np.all(nm <= nv), key   # jede Lösung gehört zu genau einem Vektor
        assert np.all((nm == 0) == (ns == nv)), key                       # kein Vektor mit zwei Lösungen ⇔ genau eine Lösung je Vektor


def test_constructed_family_rows_have_the_binomial_size():
    fr = ev.load_frozen()["construct"]
    for kind in ("plain", "disturbed"):
        for n, rows in fr[kind].items():
            assert set(rows["F"]) == {comb(int(n), int(n) // 2)}, (kind, n)
    assert all(rows["E"] == [2] and rows["K"] == [comb(int(n), int(n) // 2) - 2] for n, rows in fr["plain"].items())


@pytest.mark.parametrize("fam,R", CELLS)
def test_instance_numbers_0_to_2_are_the_instances_the_app_builds(fam, R):
    """Die ersten Instanzen jeder kleinen Zelle neu gerechnet über denselben Weg wie die App (Zufalls-Seed = Instanznummer)."""
    for n in (8, 12):
        rows = ev.load_frozen()["cells"][ev.cell_key(fam, R, n)]
        for inst in range(3):
            a = ev.analyse(ev.Settings(special=C.SPECIAL_RANDOM, fam=fam, R=R, n=n, seed=inst))
            assert (a.size, a.corners, a.edge) == (rows["F"][inst], rows["E"][inst], rows["K"][inst]), (fam, R, n, inst)
            assert a.inst == S.generate_instance(n, fam, R, inst)


def test_quick_recompute_equals_the_file():
    assert _tool().check(quick=True) == 0


def test_a_manipulated_row_is_found_by_the_check(tmp_path, monkeypatch):
    """Gegenprobe zum Test davor: die Prüfung schlägt an, wenn eine Messreihe falsch ist."""
    tool = _tool()
    data = json.loads((ROOT / C.FROZEN_FILE).read_text(encoding="utf-8"))
    data["cells"][ev.cell_key("gegenläufig", 10, 8)]["F"][0] += 1
    fake = tmp_path / "frozen.json"
    fake.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(tool, "TARGET", fake)
    monkeypatch.setattr(tool, "QUICK_N", (8,))       # nur die manipulierte Größe neu rechnen (spart Zeit)
    monkeypatch.setattr(tool, "QUICK_BIG", {})
    assert tool.check(quick=True) >= 1


@pytest.mark.parametrize("fam,R", CELLS)
def test_control_block_agrees_with_the_main_block_within_sampling_error(fam, R):
    """Kontrollblock (Instanznummern 1000 bis 1099) gegen Hauptblock (0 bis 99): Mittelwerte der Frontgröße liegen innerhalb von fünf Standardfehlern (Stichprobenfehler, keine Plattformfrage)."""
    for n in [n for n in C.FROZEN_N if n <= 50]:
        a = np.array(ev.load_frozen()["cells"][ev.cell_key(fam, R, n)]["F"], dtype=float)
        b = np.array(ev.load_frozen()["check"][ev.cell_key(fam, R, n)]["F"], dtype=float)
        se = sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
        assert abs(a.mean() - b.mean()) <= 5 * se + 0.05, (fam, R, n, a.mean(), b.mean())


def test_every_family_cell_grows_or_stays_with_n():
    """Mittlere Frontgröße steigt (nicht streng) mit n; nur 'gleichläufig' darf wegen der kleinen Werte um höchstens 0,3 Punkte schwanken."""
    for fam, R in CELLS:
        means = [ev.frozen_cell(fam, R, n)["mean"] for n in C.FROZEN_N]
        tol = 0.3 if fam == "gleichläufig" else 0.0
        assert all(b >= a - tol for a, b in zip(means, means[1:])), (fam, R, means)

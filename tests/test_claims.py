"""Jede Zahl der README und der App-Texte, nachgerechnet (DEMO-PLAYBOOK §4): aus `prd_frozen.json` über dieselben Auswertungsfunktionen wie in der App,
bei Handwerten und kleinen Fällen durch Neu-Rechnen. Zu jeder Absolutaussage gibt es eine Gegenprobe (wo sie nicht mehr gilt).

Zähleinheiten: Frontpunkte (Vektoren), Aufrufe, Instanzen, Teilmengen. „Mittel je Instanz“ und „gepoolt“ sind getrennte Zahlen."""

import re
from math import comb
from pathlib import Path

import numpy as np
import pytest

import prd_algorithm as A
import prd_constants as C
import prd_evaluation as ev
import prd_scenario as S
import prd_texts as T

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")


def cell(fam, R, n):
    return ev.frozen_cell(fam, R, n)


def has(text: str, *fragments: str):
    for f in fragments:
        assert f in text, f"README nennt nicht: {f}"


def test_front_sizes():
    g50, g100 = cell("gegenläufig", 100, 50), cell("gegenläufig", 100, 100)
    has(README, f"**{ev.comma(g50['mean'], 1)}** Punkte im Mittel (Median {ev.fmt_median(g50['median'])}, größte {g50['max']})",
        f"**{ev.comma(g100['mean'], 1)}** (Median {ev.fmt_median(g100['median'])}, größte {g100['max']}), Faktor {ev.comma(g100['mean'] / g50['mean'], 1)}")
    u50, u100 = cell("unkorreliert", 100, 50), cell("unkorreliert", 100, 100)
    has(README, f"n = 50: **{ev.comma(u50['mean'], 1)}**; n = 100: **{ev.comma(u100['mean'], 1)}**")
    p50, p100 = cell("gleichläufig", 100, 50), cell("gleichläufig", 100, 100)
    has(README, f"n = 50: **{ev.comma(p50['mean'], 1)}**; n = 100: **{ev.comma(p100['mean'], 1)}** (größte {p100['max']})")
    # Zahlen des Plans (Vormessung) mit demselben Generator wieder erzeugt
    assert (ev.comma(g50["mean"], 1), ev.comma(g100["mean"], 1)) == ("143,5", "392,1") and g50["median"] == 141 and g50["max"] == 235
    assert (ev.comma(p50["mean"], 1), ev.comma(p100["mean"], 1)) == ("2,5", "4,8")
    assert all(cell(f, R, 100)["count"] == 100 for f in C.FAMILIES for R in C.R_CHOICES)
    # Gegenprobe: „klein“ nur für gleichläufig; die beiden anderen Familien haben bei n = 100 mindestens das Fünffache an Punkten
    assert max(cell("gleichläufig", R, n)["max"] for R in C.R_CHOICES for n in C.FROZEN_N) <= 14
    assert min(cell(f, R, 100)["mean"] for f in ("unkorreliert", "gegenläufig") for R in C.R_CHOICES) > 5 * max(cell("gleichläufig", R, 100)["mean"] for R in C.R_CHOICES)


def test_unsupported_shares():
    for fam, vals in (("gegenläufig", ("0,90", "0,93")), ("unkorreliert", ("0,74", "0,85")), ("gleichläufig", ("0,07", "0,22"))):
        a, b = ev.comma(cell(fam, 100, 50)["share_mean"]), ev.comma(cell(fam, 100, 100)["share_mean"])
        assert (a, b) == vals, fam
    has(README, "gegenläufig R = 100: **0,90** (n = 50), **0,93** (n = 100); unkorreliert R = 100: **0,74**, **0,85**; gleichläufig R = 100: **0,07**, **0,22**")
    pos = cell("gleichläufig", 100, 100)
    assert ev.comma(pos["share_pooled"]) == "0,30" and ev.comma(pos["share_mean"]) == "0,22"      # verschiedene Zähleinheiten: gepoolt gegen Mittel je Instanz
    neg = cell("gegenläufig", 100, 100)
    assert ev.comma(neg["share_pooled"]) == ev.comma(neg["share_mean"]) == "0,93"
    has(README, "gleichläufig R = 100, n = 100: **0,30** (Mittel je Instanz 0,22)")
    # „der Anteil wächst mit n“: nicht fallend in allen vier Zellen der Familien unkorreliert und gegenläufig
    for fam in ("unkorreliert", "gegenläufig"):
        for R in C.R_CHOICES:
            s = [cell(fam, R, n)["share_mean"] for n in C.FROZEN_N]
            assert all(b >= a for a, b in zip(s, s[1:])), (fam, R, s)


def test_instances_without_unsupported():
    got = {(f, n): ev.comma(cell(f, 100, n)["without_unsupported"]) for f in C.FAMILIES for n in (8, 20, 100)}
    assert (got["unkorreliert", 8], got["unkorreliert", 20]) == ("0,61", "0,06")
    assert (got["gegenläufig", 8], got["gegenläufig", 20]) == ("0,13", "0,00")
    assert (got["gleichläufig", 20], got["gleichläufig", 100]) == ("0,97", "0,40")
    has(README, "**0,61** der Instanzen bei n = 8, **0,06** bei n = 20", "**0,13** und **0,00**", "**0,97** bei n = 20, **0,40** bei n = 100")
    # Gegenprobe zur Absolutaussage „bei großem n hat jede Instanz nicht unterstützte Punkte“: gilt für unkorreliert und gegenläufig ab n = 50, nicht für gleichläufig
    for f in ("unkorreliert", "gegenläufig"):
        assert all(cell(f, R, n)["without_unsupported"] == 0 for R in C.R_CHOICES for n in (50, 75, 100)), f
    assert cell("gleichläufig", 100, 100)["without_unsupported"] > 0.3


def test_edge_points():
    assert cell("gegenläufig", 10, 50)["with_edge"] == 79 and cell("gegenläufig", 100, 50)["with_edge"] == 11
    has(README, "in **79** von 100 Instanzen mindestens einer", "in **11** von 100")
    # Gegenprobe: in der konstruierten Familie sind alle Frontpunkte außer den Ecken Kantenpunkte (dort ist die Aussage „selten“ falsch)
    assert ev.frozen_construct(16, False)["size"] - 2 == comb(16, 8) - 2


def test_dichotomic_call_formula():
    total = hits = 0
    for block in ("cells", "check"):
        for key in ev.load_frozen()[block]:
            s = ev.summarize_cell(ev.load_frozen()[block][key])
            total += s["count"]
            hits += s["calls_formula"]
    assert (total, hits) == (9600, 9600)
    has(README, "**9 600** von 9 600 eingefrorenen Instanzen (5 400 und 4 200)", "9 600")
    # Gegenprobe: eine falsche Formel (2E statt 2E − 1) träfe keine einzige Instanz
    rows = ev.load_frozen()["cells"][ev.cell_key("gegenläufig", 100, 20)]
    assert not any(c == 2 * e for c, e in zip(rows["C"], rows["E"]))


def test_handbeispiel():
    h = S.hand_instance()
    F = A.front_dp_fast(*h.arrays(), h.cap)
    info = A.analyse_front(F)
    assert (info["size"], info["corners"], info["unsupported"], info["calls"]) == (5, 3, 2, 5)
    assert [tuple(F[i]) for i in range(5) if info["classes"][i] == A.CLASS_UNSUPPORTED] == [(7, 14), (14, 7)]
    has(README, "5 Frontpunkte, 3 Ecken, **2** nicht unterstützt ((7, 14) und (14, 7)), 5 Aufrufe")
    # stetig: das Maximum der zweiten Zielgröße bei erster Zielgröße = 7 ist 14,2 (LP), also wird (7, 14) dominiert
    sp = pytest.importorskip("scipy.optimize")
    res = sp.linprog([-v for v in h.p2], A_ub=[list(h.w)], b_ub=[h.cap], A_eq=[list(h.p1)], b_eq=[7], bounds=[(0, 1)] * 4, method="highs")
    assert res.status == 0 and round(-res.fun, 1) == 14.2
    has(README, "(7; 14,2)")


def test_construction():
    p16, p22 = ev.frozen_construct(16, False), ev.frozen_construct(22, False)
    assert (p16["size"], p16["corners_mean"], p16["unsupported_mean"], p22["size"]) == (12870, 2.0, 0.0, 705432)
    has(README, "n = 16: **12 870** Punkte, 2 Ecken, **0** nicht unterstützt; n = 22: **705 432** Punkte")
    d8, d16 = ev.frozen_construct(8, True), ev.frozen_construct(16, True)
    assert (ev.comma(d8["share_mean"], 3), ev.comma(d16["share_mean"], 3)) == ("0,917", "0,998") and d8["runs"] == 5
    has(README, "**0,917** bei n = 8, **0,998** bei n = 16")
    # n = 8 mit 200 statt 5 Störungen (live gerechnet): schon die zweite Nachkommastelle ändert sich
    rows = [ev.construct_row(8, C.CONSTRUCT_D, s) for s in range(200)]
    assert ev.comma(float(np.mean([(f - e - k) / f for f, e, k in rows])), 3) == "0,902"
    has(README, "mit 200 statt 5 Störungen liegt der Mittelwert bei 0,902")
    g = cell("gegenläufig", 100, 16)
    assert (ev.comma(g["mean"], 1), ev.comma(g["share_mean"])) == ("24,2", "0,72")
    has(README, "**24,2** Punkte, Anteil nicht unterstützt **0,72**")
    # Konstruktion live nachgerechnet bis n = 16, alle Größen binomial; ungestört nie ein nicht unterstützter Punkt
    for n in range(4, 17, 2):
        inst = S.worst_case_instance(n)
        F = A.front_dp_fast(*inst.arrays(), inst.cap)
        assert len(F) == comb(n, n // 2) and np.all(A.classify_points(F) != A.CLASS_UNSUPPORTED)
    # Gegenprobe zu „Frontgröße und Anteil folgen nicht auseinander“: in den Zufallsfamilien wachsen beide gemeinsam (Rangkorrelation über die n-Stufen > 0,9)
    for fam in ("unkorreliert", "gegenläufig"):
        sizes = [cell(fam, 100, n)["mean"] for n in C.FROZEN_N]
        shares = [cell(fam, 100, n)["share_mean"] for n in C.FROZEN_N]
        assert np.corrcoef(np.argsort(np.argsort(sizes)), np.argsort(np.argsort(shares)))[0, 1] > 0.9


def test_ties():
    t = ev.frozen_ties("gegenläufig", 10, 20)
    assert (ev.comma(t["share_mean"]), ev.comma(t["per_vector"]), t["with_tie"]) == ("0,33", "1,63", 92)
    has(README, "**0,33** der Frontvektoren mit mehr als einer Lösung, **1,63** Lösungen je Vektor, in **92** von 100 Instanzen")
    g = ev.frozen_ties("gegenläufig", 100, 20)
    assert (ev.comma(g["share_mean"]), ev.comma(g["per_vector"]), g["with_tie"]) == ("0,01", "1,01", 20)
    has(README, "gegenläufig R = 100, n = 20: 0,01 und 1,01, in 20 von 100 Instanzen")
    assert ev.frozen_ties("unkorreliert", 100, 16)["with_tie"] == 0 and ev.frozen_ties("unkorreliert", 100, 20)["with_tie"] == 4
    assert all(ev.frozen_ties("gleichläufig", 100, n)["with_tie"] == 0 for n in C.TIES_N)
    has(README, "n = 16 in 0 von 100, n = 20 in **4** von 100 Instanzen; gleichläufig R = 100: in 0 von 100")
    # Gegenprobe zu „kein Gleichstand“: die Aussage gilt nur für diese Zellen; bei R = 10 gibt es in jeder Familie Gleichstände
    assert all(ev.frozen_ties(f, 10, n)["with_tie"] > 0 for f in C.FAMILIES for n in C.TIES_N)


def test_readme_test_references_exist():
    names = set(re.findall(r"`(test_[a-z_]+)`", README))
    source = "\n".join(p.read_text(encoding="utf-8") for p in (ROOT / "tests").glob("test_*.py"))
    assert names, "README nennt keine Tests"
    for name in names:
        assert f"def {name}(" in source, name


def test_numbers_in_the_limits_text_are_the_frozen_numbers():
    text = T.limits_markdown()
    pos50, pos100 = cell("gleichläufig", 100, 50), cell("gleichläufig", 100, 100)
    assert f"{ev.comma(pos50['mean'], 1)} Punkte bei n = 50, {ev.comma(pos100['mean'], 1)} bei n = 100" in text
    assert f"{ev.comma(pos100['share_mean'])} der Punkte (gepoolt, also Summe nicht unterstützter durch Summe aller Punkte, {ev.comma(pos100['share_pooled'])}" in text
    assert "(2,5 Punkte bei n = 50, 4,8 bei n = 100" in text and "0,22" in text and "0,30" in text


def test_preset_help_statements_hold_for_their_instances():
    def analysis(name):
        return ev.analyse(ev.Settings(**C.PRESETS[name]))

    h = analysis("Kleinstes Beispiel (H1)")
    assert (h.size, h.corners, h.unsupported) == (5, 3, 2)
    assert "fünf Frontpunkte, drei Ecken, zwei nicht unterstützte" in C.PRESET_HELP["Kleinstes Beispiel (H1)"]
    neg = analysis("Gegenläufig")
    assert neg.inst.n == 12 and neg.unsupported > 0 and "mit 12 Sendungen" in C.PRESET_HELP["Gegenläufig"]
    pos = analysis("Gleichläufig (Gegenprobe)")
    assert pos.inst.n == 12 and pos.size <= 4 and pos.unsupported <= 1 and "die Front ist klein" in C.PRESET_HELP["Gleichläufig (Gegenprobe)"]
    big = analysis("Große Front, alles unterstützt")
    assert (big.size, big.corners, big.unsupported) == (924, 2, 0) and comb(12, 6) == 924
    assert "924 Frontpunkte, alle unterstützt, nur zwei sind Ecken" in C.PRESET_HELP["Große Front, alles unterstützt"]
    tie = analysis("Gleichstände")
    _, cnt = A.solution_counts(*tie.inst.arrays(), tie.inst.cap)
    assert tie.inst.n == 12 and cnt.max() >= 2 and "Werte nur bis 10" in C.PRESET_HELP["Gleichstände"] and tie.settings.R == 10
    assert (tie.size, int(cnt.sum()), int((cnt >= 2).sum())) == (9, 15, 4)


def test_instance_ranges_named_in_the_app_text_are_the_constants():
    app = (ROOT / "app.py").read_text(encoding="utf-8")
    first, count = 0, C.FROZEN_INSTANCES
    assert f"Zufalls-Seeds {first} bis {first + count - 1}" in app and count == 100
    assert f"1000 bis {C.FROZEN_CHECK_BLOCK + count - 1}" in app and C.FROZEN_CHECK_BLOCK == 1000
    assert f"{C.TIES_INSTANCE_START} bis {C.TIES_INSTANCE_START + 99}" in app and C.TIES_INSTANCE_START == 3000
    assert f"n von {C.FROZEN_N[0]} bis {C.FROZEN_N[-1]}" in app and (C.FROZEN_N[0], C.FROZEN_N[-1]) == (8, 100)
    assert C.TIES_N == (16, 20) and "n = 16 und 20" in app and "n = 16 und 20" in README
    # die Instanzen der Messreihe sind die mit Zufalls-Seed 0 bis 99: Gegenprobe über die erste Zeile jeder Zelle
    rows = ev.load_frozen()["cells"][ev.cell_key("unkorreliert", 10, 8)]
    assert rows["F"][7] == ev.front_row("unkorreliert", 10, 8, 7)[0]


def test_text_does_not_claim_what_was_not_measured():
    for forbidden in ("exponentiell wächst", "polynomial wächst", "O(n", "schneller als"):
        assert forbidden not in README and forbidden not in T.limits_markdown(), forbidden

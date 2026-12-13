"""Verdikte an von Hand gesetzten Werten (DEMO-PLAYBOOK §12): jede Zahl im Text und jede Schwelle der Art steht hier.

Die Verdikte sind reine Funktionen (Art, Text) und bekommen Zahlen, keine Zufalls-Seeds. Je Preset der erwartete Verdikt-Satz steht in test_app.py (AppTest)."""

import prd_evaluation as ev


def cell(mean, median, count=100, mx=235, mn=1):
    return {"mean": mean, "median": median, "count": count, "max": mx, "min": mn}


def test_front_size_large_cell_names_mean_median_max_and_factor():
    kind, text = ev.verdict_front_size("gegenläufig", 100, cell(143.5, 141, mx=235), cell(392.1, 390, mx=500))
    assert kind == "success"
    assert text == ("Familie gegenläufig, R = 100, n = 50: im Mittel 143,5 Punkte (100 Instanzen, Median 141, größte 235); "
                    "n von 50 auf 100: Faktor 2,7 (392,1 im Mittel).")


def test_front_size_threshold_is_inclusive_at_20_points_at_n_100():
    assert ev.verdict_front_size("x", 10, cell(10, 10), cell(20.0, 20))[0] == "success"
    assert ev.verdict_front_size("x", 10, cell(10, 10), cell(19.9, 20))[0] == "info"


def test_front_size_small_cell_says_the_front_stays_small():
    kind, text = ev.verdict_front_size("gleichläufig", 100, cell(2.5, 2), cell(4.8, 4, mx=11))
    assert kind == "info"
    assert text == "Familie gleichläufig, R = 100: die Front bleibt klein, 2,5 Punkte im Mittel bei n = 50 und 4,8 bei n = 100 (je 100 Instanzen, größte bei n = 100: 11)."


def test_median_with_half_is_shown_with_one_decimal():
    assert ev.fmt_median(141.0) == "141" and ev.fmt_median(2.5) == "2,5"
    assert ev.fmt_int(12870) == "12 870" and ev.fmt_int(705432) == "705 432" and ev.comma(0.4) == "0,40"


def test_weighted_sum_verdict_hand_instance_h1():
    kind, text = ev.verdict_gewichtssumme(5, 3, 0, 5)
    assert (kind, text) == ("info", "Von 5 Frontpunkten findet keine Gewichtung 2 (0,40); 3 Ecken, dichotomisch 5 Aufrufe.")


def test_weighted_sum_verdict_all_corners():
    assert ev.verdict_gewichtssumme(2, 2, 0, 3) == ("success", "Alle 2 Frontpunkte sind Ecken; 3 Aufrufe der Gewichtssumme genügen.")


def test_weighted_sum_verdict_constructed_family_no_effect_case():
    kind, text = ev.verdict_gewichtssumme(6, 2, 4, 3)
    assert kind == "warning"
    assert text == ("Alle 6 Frontpunkte sind unterstützt, aber nur 2 sind Ecken; die 4 Punkte auf Kanten liefert die Gewichtssumme mit der Regel „größtes p1“ nie "
                    "(hier 3 Aufrufe, nur die 2 Ecken).")


def test_weighted_sum_verdict_with_edge_points_and_unsupported_ones():
    kind, text = ev.verdict_gewichtssumme(10, 4, 2, 7)
    assert kind == "info" and text.startswith("Von 10 Frontpunkten findet keine Gewichtung 4 (0,40); 4 Ecken, dichotomisch 7 Aufrufe.")
    assert text.endswith("2 weitere Punkte liegen auf Kanten; die Regel „größtes p1“ liefert sie nie.")


def test_instances_without_unsupported_names_both_sizes_and_the_edge_caveat():
    small = {"n": 8, "without_unsupported": 0.61, "count": 100}
    large = {"n": 20, "without_unsupported": 0.06, "count": 100}
    kind, text = ev.verdict_instances_without("unkorreliert", 100, small, large)
    assert kind == "info"
    assert text == ("unkorreliert, R = 100: 0,61 der Instanzen bei n = 8 ohne nicht unterstützten Punkt, 0,06 bei n = 20 (100 Instanzen); "
                    "„alle unterstützt“ heißt nicht „alle von der Gewichtssumme geliefert“ (Kanten).")


def test_construction_verdict_names_plain_disturbed_and_comparison():
    plain = {"size": 12870, "unsupported_mean": 0.0, "corners_mean": 2.0}
    dist = {"runs": 5, "share_mean": 0.9968, "share_min": 0.9966, "share_max": 0.9984}
    comp = {"mean": 24.2, "share_mean": 0.72, "count": 100}
    kind, text = ev.verdict_construction(16, plain, dist, comp)
    assert kind == "info"
    assert text == ("n = 16: 12 870 Punkte; ungestört 0 nicht unterstützt (2 Ecken); gestört (D = 3, 5 Störungen) Anteil nicht unterstützt 0,997 (0,997 bis 0,998); "
                    "zum Vergleich gegenläufig R = 100, n = 16: 24,2 Punkte im Mittel, Anteil nicht unterstützt 0,72 (je Instanz, 100 Instanzen).")


def test_ties_verdict_t1_and_no_tie_case():
    assert ev.verdict_ties(2, 3, 1) == ("success", "0,50 der Frontvektoren haben mehr als eine Lösung (3 Lösungen, 2 Vektoren; 1,50 Lösungen je Vektor).")
    assert ev.verdict_ties(5, 5, 0) == ("info", "Jeder der 5 Frontvektoren hat genau eine Lösung: kein Gleichstand.")


def test_ties_band_verdict_names_both_sizes():
    t16 = {"share_mean": 0.275, "per_vector": 1.459, "with_tie": 92, "count": 100}
    t20 = {"share_mean": 0.332, "per_vector": 1.629, "with_tie": 92, "count": 100}
    kind, text = ev.verdict_ties_band("gegenläufig", 10, t16, t20)
    assert kind == "info"
    assert text == ("gegenläufig, R = 10, n = 16: 0,28 der Frontvektoren mit mehr als einer Lösung (1,46 Lösungen je Vektor; in 92 von 100 Instanzen mindestens ein Gleichstand); "
                    "n = 20: 0,33 der Frontvektoren mit mehr als einer Lösung (1,63 Lösungen je Vektor; in 92 von 100 Instanzen mindestens ein Gleichstand).")

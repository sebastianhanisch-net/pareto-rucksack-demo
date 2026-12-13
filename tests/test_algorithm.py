"""Kern gegen Handrechnung (Handbeispiele H1, W1, T1) und gegen die Aufzählung; Selbsttests, die einen eingebauten Fehler finden müssen.

Die Handwerte stehen als Zahlen im Test (nicht aus dem Code abgeschrieben): H1 (n = 4, Ladevolumen 1, Kapazität 2) hat die Paare ab (10, 10), ac (15, 6), ad (14, 7), bc (7, 14),
bd (6, 15), cd (11, 11); (10, 10) wird von (11, 11) dominiert."""

from fractions import Fraction
from math import comb

import numpy as np
import pytest

import prd_algorithm as A
import prd_scenario as S
from conftest import H1_FRONT, as_tuples, brute_force_front


def test_h1_front_by_all_three_methods(h1):
    w, p1, p2 = h1.arrays()
    assert as_tuples(A.enumerate_front(w, p1, p2, h1.cap)) == H1_FRONT
    assert as_tuples(A.front_dp_fast(w, p1, p2, h1.cap)) == H1_FRONT
    lists, _ = A.nu_lists(w, p1, p2, h1.cap)
    assert as_tuples(A.front_of_states(lists[-1])) == H1_FRONT


def test_h1_textbook_lists_have_lengths_2_4_7_10(h1):
    """Von Hand: nach a 2 Zustände, nach b 4, nach c 7 (4 Zustände plus 3 Verlängerungen; die vierte, (3, ...), passt nicht in die Kapazität 2, nichts wird gestrichen),
    nach d 10 (7 plus 4 Verlängerungen sind 11 Kandidaten; (2, 10, 10) ist von (2, 11, 11) dominiert)."""
    w, p1, p2 = h1.arrays()
    lists, cands = A.nu_lists(w, p1, p2, h1.cap)
    assert [len(x) for x in lists] == [1, 2, 4, 7, 10]
    assert cands == [2, 4, 7, 11]
    assert sorted(s for s in lists[-1] if s[0] == 2) == [(2, 6, 15), (2, 7, 14), (2, 11, 11), (2, 14, 7), (2, 15, 6)]


def test_h1_classes_and_share(h1):
    w, p1, p2 = h1.arrays()
    F = A.front_dp_fast(w, p1, p2, h1.cap)
    info = A.analyse_front(F)
    assert list(info["classes"]) == [A.CLASS_CORNER, A.CLASS_UNSUPPORTED, A.CLASS_CORNER, A.CLASS_UNSUPPORTED, A.CLASS_CORNER]
    assert (info["size"], info["corners"], info["edge"], info["unsupported"]) == (5, 3, 0, 2)
    assert info["share"] == 2 / 5
    assert info["calls"] == 5   # 2·3 − 1


def test_h1_weight_ranges_exact(h1):
    """Gewichtsbereich der Ecke (11, 11): 6·λ... von Hand: gegen (6,15) gleich bei λ = 4/9, gegen (15,6) gleich bei λ = 5/9."""
    F = np.array(H1_FRONT)
    assert A.support_interval(F, 2) == (Fraction(4, 9), Fraction(5, 9))
    assert A.support_interval(F, 0) == (Fraction(0), Fraction(4, 9))
    assert A.support_interval(F, 4) == (Fraction(5, 9), Fraction(1))
    assert A.support_interval(F, 1) is None and A.support_interval(F, 3) is None


def test_h1_scalar_calls_and_ties(h1):
    """Gewichtung (9, 9): 198 für (11, 11), 189 für alle anderen. Gewichtung (4, 5): Gleichstand 99 zwischen (6, 15) und (11, 11): das größte p1 gewinnt. (5, 4): Gleichstand (11, 11) und (15, 6)."""
    F = np.array(H1_FRONT)
    assert tuple(F[A.scalar_best_on_front(F, 9, 9)]) == (11, 11)
    assert tuple(F[A.scalar_best_on_front(F, 4, 5)]) == (11, 11)
    assert tuple(F[A.scalar_best_on_front(F, 5, 4)]) == (15, 6)
    calls = A.dichotomic_calls(F)
    assert len(calls) == 5
    assert sorted({tuple(F[i]) for (_, _, i, _) in calls}) == [(6, 15), (11, 11), (15, 6)]


def test_w1_all_supported_but_two_corners():
    """W1: p1 = 1, 2, 4, 8; p2 = 15, 14, 12, 8; zwei Sendungen: alle sechs Paare haben p1 + p2 = 32: Front C(4, 2) = 6, alle unterstützt, 2 Ecken, 3 Aufrufe."""
    w = np.ones(4, dtype=np.int64)
    F = A.enumerate_front(w, np.array([1, 2, 4, 8]), np.array([15, 14, 12, 8]), 2)
    assert as_tuples(F) == [(3, 29), (5, 27), (6, 26), (9, 23), (10, 22), (12, 20)]
    info = A.analyse_front(F)
    assert (info["size"], info["corners"], info["edge"], info["unsupported"], info["calls"]) == (6, 2, 4, 0, 3)
    found = {tuple(F[i]) for (_, _, i, _) in A.dichotomic_calls(F)}
    assert found == {(3, 29), (12, 20)}


def test_t1_ties_count_vectors_not_solutions():
    """T1: (1,2), (2,1), (1,2), höchstens zwei: Front (2,4) mit einer Lösung ({a,c}), (3,3) mit zwei ({a,b}, {b,c}): 3 Lösungen, 2 Vektoren."""
    F, cnt = A.solution_counts(np.ones(3, dtype=np.int64), np.array([1, 2, 1]), np.array([2, 1, 2]), 2)
    assert as_tuples(F) == [(2, 4), (3, 3)] and list(cnt) == [1, 2]


def test_constructed_family_has_binomial_front_and_two_corners():
    for n in (4, 6, 8, 10, 12):
        inst = S.worst_case_instance(n)
        w, p1, p2 = inst.arrays()
        F = A.front_dp_fast(w, p1, p2, inst.cap)
        info = A.analyse_front(F)
        assert info["size"] == comb(n, n // 2) and info["corners"] == 2 and info["unsupported"] == 0 and info["edge"] == info["size"] - 2
        assert len(A.dichotomic_calls(F)) == 3


def test_disturbed_construction_keeps_the_front_size():
    for n in (4, 6, 8, 10):
        for s in range(3):
            inst = S.worst_case_instance(n, 3, s)
            w, p1, p2 = inst.arrays()
            F = A.front_dp_fast(w, p1, p2, inst.cap)
            assert len(F) == comb(n, n // 2)
            assert np.array_equal(F, A.enumerate_front(w, p1, p2, inst.cap))


@pytest.mark.parametrize("fam", ["unkorreliert", "gegenläufig", "gleichläufig"])
@pytest.mark.parametrize("R", [10, 100])
def test_dp_equals_enumeration_equals_textbook_on_random_instances(fam, R):
    for inst_no in range(4):
        inst = S.generate_instance(9, fam, R, 500 + inst_no)
        w, p1, p2 = inst.arrays()
        expected = brute_force_front(inst)
        assert as_tuples(A.enumerate_front(w, p1, p2, inst.cap)) == expected
        assert as_tuples(A.front_dp_fast(w, p1, p2, inst.cap)) == expected
        lists, _ = A.nu_lists(w, p1, p2, inst.cap)
        assert as_tuples(A.front_of_states(lists[-1])) == expected


def test_self_test_wrong_dominance_is_found():
    """Eine absichtlich falsche Dominanz (nur Erlös vergleichen) streicht Zustände, die die Front braucht: in mindestens 10 von 20 Mini-Instanzen weicht die Front ab."""
    bad = 0
    for k in range(20):
        inst = S.generate_instance(8, "gegenläufig", 10, 900 + k)
        w, p1, p2 = inst.arrays()
        lists, _ = A.nu_lists(w, p1, p2, inst.cap, dominates=lambda s, t: s != t and s[0] <= t[0] and s[1] >= t[1])
        bad += 0 if np.array_equal(A.front_of_states(lists[-1]), A.enumerate_front(w, p1, p2, inst.cap)) else 1
    assert bad >= 10, bad


def test_self_test_hull_without_edge_points_differs_from_the_definition():
    """Die Hülle ohne Kantenpunkte (strict=False) behält bei n = 6 nur 2 von 20 Punkten der konstruierten Familie."""
    inst = S.worst_case_instance(6)
    w, p1, p2 = inst.arrays()
    F = A.front_dp_fast(w, p1, p2, inst.cap)
    assert len(F) == 20
    assert len(A.hull_chain(F, strict=False)) == 2 and len(A.hull_chain(F)) == 20


def test_every_variant_deviates_somewhere():
    """Zweig-Test (Nullspalte = Bug-Signal): die schnelle DP streicht anders als die Lehrbuch-DP (andere Listenlängen), liefert aber dieselbe Front; die Gleichstandsregel ändert die Ergebnisse."""
    differs_lists = differs_tie = 0
    for k in range(10):
        inst = S.generate_instance(9, "gegenläufig", 10, 1200 + k)
        w, p1, p2 = inst.arrays()
        lists, _ = A.nu_lists(w, p1, p2, inst.cap)
        F = A.front_dp_fast(w, p1, p2, inst.cap)
        differs_lists += 1 if len(lists[-1]) != len(F) else 0
        # Gleichstandsregel: „kleinstes p1“ statt „größtes p1“ liefert bei Gleichstand einen anderen Punkt
        for lam in range(1, 100):
            val = lam * F[:, 0] + (100 - lam) * F[:, 1]
            first = int(np.nonzero(val == val.max())[0][0])
            differs_tie += 1 if first != A.scalar_best_on_front(F, lam, 100 - lam) else 0
    assert differs_lists > 0 and differs_tie > 0


def test_scalar_best_on_front_equals_best_over_all_subsets():
    """Das Maximum einer positiven Gewichtung über alle Teilmengen liegt auf der Front: Aufruf auf der Front = Aufruf über die Aufzählung (mit Gleichstandsregel)."""
    for k in range(6):
        inst = S.generate_instance(10, "gegenläufig", 10, 40 + k)
        w, p1, p2 = inst.arrays()
        _, a_, b_, _ = A.enumerate_all(w, p1, p2, inst.cap)
        F = A.front_dp_fast(w, p1, p2, inst.cap)
        for lam in (1, 17, 50, 83, 99):
            val = lam * a_ + (100 - lam) * b_
            top = val.max()
            best_p1 = int(a_[val == top].max())
            best = tuple(F[A.scalar_best_on_front(F, lam, 100 - lam)])
            assert best[0] == best_p1 and lam * best[0] + (100 - lam) * best[1] == top

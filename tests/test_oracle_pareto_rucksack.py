"""Orakel-Tests (DEMO-PLAYBOOK §12): jede Kernroutine gegen einen anderen Rechenweg.

* Front: Aufzählung in reinem Python (itertools) gegen DP, Lehrbuch-DP und ε-Constraint (scipy.optimize.milp, HiGHS, mip_rel_gap = 0, jeder Wert gegen die Aufzählung geprüft:
  „Status 0“ ist kein Beweis).
* „Unterstützt“: gegen die Definition (rationales λ, Brüche) und gegen ein LP, nie gegen die Hülle der Demo.
* Gewichtssumme: jeder Aufruf gegen das Maximum über alle Teilmengen; Aufrufzahl 2E − 1.
* Gleichstände: Lösungen je Vektor gegen reines Python.
Jede Gruppe läuft über feste Instanznummern (kein Zufall im Test), zusammen unter zehn Sekunden."""

import numpy as np
import pytest

import prd_algorithm as A
import prd_scenario as S
from conftest import as_tuples, brute_force_front, brute_force_vectors, supported_by_definition

FAMILIES = ("unkorreliert", "gegenläufig", "gleichläufig")


def _instances(n_list=(6, 10), R_list=(3, 10, 100), per=2):
    for fam in FAMILIES:
        for R in R_list:
            for n in n_list:
                for k in range(per):
                    yield fam, R, n, S.generate_instance(n, fam, R, 700 + k)


def test_front_dp_and_textbook_equal_pure_python_enumeration():
    count = 0
    for fam, R, n, inst in _instances():
        w, p1, p2 = inst.arrays()
        expected = brute_force_front(inst)
        assert as_tuples(A.front_dp_fast(w, p1, p2, inst.cap)) == expected, (fam, R, n)
        assert as_tuples(A.enumerate_front(w, p1, p2, inst.cap)) == expected, (fam, R, n)
        if n <= 10:
            lists, _ = A.nu_lists(w, p1, p2, inst.cap)
            assert as_tuples(A.front_of_states(lists[-1])) == expected, (fam, R, n)
        count += 1
    assert count == 36


def test_front_equals_epsilon_constraint_from_milp_with_every_value_checked():
    """ε-Constraint in zwei Stufen mit HiGHS: Erlös maximieren bei Pünktlichkeit ≥ ε, dann Pünktlichkeit bei diesem Erlös; jeder Wert gegen die Aufzählung."""
    sp = pytest.importorskip("scipy.optimize")
    done = 0
    for fam in FAMILIES:
        for R in (10, 100):
            inst = S.generate_instance(6, fam, R, 710)
            w, p1, p2 = (np.array(x, dtype=float) for x in (inst.w, inst.p1, inst.p2))
            vecs = list(brute_force_vectors(inst))
            found, eps = [], 0
            while True:
                r1 = sp.milp(-p1, constraints=[sp.LinearConstraint(np.array([w, p2]), [-np.inf, eps], [inst.cap, np.inf])], integrality=np.ones(6), bounds=sp.Bounds(0, 1),
                             options={"mip_rel_gap": 0})
                if r1.status == 2:
                    break
                assert r1.status == 0
                v1 = round(-r1.fun)
                r2 = sp.milp(-p2, constraints=[sp.LinearConstraint(np.array([w, p1]), [-np.inf, v1], [inst.cap, np.inf])], integrality=np.ones(6), bounds=sp.Bounds(0, 1),
                             options={"mip_rel_gap": 0})
                assert r2.status == 0
                v2 = round(-r2.fun)
                # Wert gegen die Aufzählung
                best1 = max(a for a, b in vecs if b >= eps)
                best2 = max(b for a, b in vecs if a >= best1)
                assert (v1, v2) == (best1, best2), (fam, R, eps)
                found.append((v1, v2))
                eps = v2 + 1
            assert sorted(found) == brute_force_front(inst), (fam, R)
            done += 1
    assert done == 6


def test_supported_classes_equal_definition_and_lp():
    sp = pytest.importorskip("scipy.optimize")
    n_points = n_lp = 0
    for fam, R, n, inst in _instances(n_list=(10, 12), per=4):
        F = A.front_dp_fast(*inst.arrays(), inst.cap)
        front = as_tuples(F)
        cls = A.classify_points(F)
        for j in range(len(front)):
            assert supported_by_definition(front, j) == (cls[j] != A.CLASS_UNSUPPORTED), (fam, R, n, j)
            n_points += 1
            if n_lp < 150:
                # LP: max s unter λ·(q − r) ≥ 0 für alle Frontpunkte r, λ_k ≥ s, λ1 + λ2 = 1; unterstützt ⇔ s* > 0
                q = front[j]
                rows = [[-(q[0] - r[0]), -(q[1] - r[1]), 0.0] for k, r in enumerate(front) if k != j] + [[-1.0, 0.0, 1.0], [0.0, -1.0, 1.0]]
                res = sp.linprog([0, 0, -1], A_ub=np.array(rows, dtype=float), b_ub=np.zeros(len(rows)), A_eq=[[1, 1, 0]], b_eq=[1], bounds=[(0, 1), (0, 1), (None, None)], method="highs")
                lp_supported = res.status == 0 and -res.fun > 1e-9
                assert lp_supported == (cls[j] != A.CLASS_UNSUPPORTED), (fam, R, n, j)
                n_lp += 1
    assert n_points >= 150 and n_lp == 150


def test_corner_and_edge_classes_equal_definition_by_interval_length():
    """Ecke ⇔ das Gewichtsintervall hat positive Breite; Kantenpunkt ⇔ unterstützt, aber das Intervall ist ein einzelnes λ (exakt mit Brüchen, von der Hülle der Demo unabhängig:
    support_interval rechnet nur mit Paaren von Frontpunkten)."""
    seen_edge = 0
    for fam, R, n, inst in _instances(n_list=(10,), R_list=(10,), per=3):
        F = A.front_dp_fast(*inst.arrays(), inst.cap)
        cls = A.classify_points(F)
        for j in range(len(F)):
            iv = A.support_interval(F, j)
            if iv is None:
                assert cls[j] == A.CLASS_UNSUPPORTED
            elif iv[0] == iv[1]:
                assert cls[j] == A.CLASS_EDGE
                seen_edge += 1
            else:
                assert cls[j] == A.CLASS_CORNER
    assert seen_edge > 0   # der Zweig „Kantenpunkt“ kommt in den Instanzen vor


def test_weighted_sum_calls_are_maxima_over_all_subsets_and_count_2e_minus_1():
    checked = 0
    for fam, R, n, inst in _instances(n_list=(8, 10), R_list=(10, 100), per=4):
        F = A.front_dp_fast(*inst.arrays(), inst.cap)
        vecs = list(brute_force_vectors(inst))
        calls = A.dichotomic_calls(F)
        E = int(np.sum(A.classify_points(F) == A.CLASS_CORNER))
        assert len(calls) == (2 if E == 1 else 2 * E - 1), (fam, R, n)
        for a, b, idx, _ in calls:
            top = max(a * x + b * y for x, y in vecs)
            best_p1 = max(x for x, y in vecs if a * x + b * y == top)
            assert (int(F[idx][0]), int(F[idx][1])) == (best_p1, (top - a * best_p1) // b), (fam, R, n, a, b)
            checked += 1
        found = {int(i) for (_, _, i, _) in calls}
        assert found == {int(j) for j in np.nonzero(A.classify_points(F) == A.CLASS_CORNER)[0]}   # gefundene Punkte = Ecken, nie ein Kantenpunkt
    assert checked > 100


def test_solution_counts_equal_pure_python():
    for fam, R, n, inst in _instances(n_list=(8, 10), R_list=(10,), per=2):
        F, cnt = A.solution_counts(*inst.arrays(), inst.cap)
        vecs = brute_force_vectors(inst)
        assert [vecs[(int(x), int(y))] for x, y in F] == [int(c) for c in cnt], (fam, n)


def test_properties_of_the_front():
    for fam, R, n, inst in _instances(n_list=(10,), per=2):
        w, p1, p2 = inst.arrays()
        F = A.front_dp_fast(w, p1, p2, inst.cap)
        assert np.all(np.diff(F[:, 0]) > 0) and np.all(np.diff(F[:, 1]) < 0)          # streng nicht dominiert
        assert len(F) <= min(F[-1][0] - F[0][0], F[0][1] - F[-1][1]) + 1              # |F| ≤ Spanne + 1
        cls = A.classify_points(F)
        assert cls[0] == A.CLASS_CORNER and cls[-1] == A.CLASS_CORNER                  # Randpunkte sind immer unterstützt
        perm = np.random.default_rng(1).permutation(n)
        assert np.array_equal(A.front_dp_fast(w[perm], p1[perm], p2[perm], inst.cap), F)   # Reihenfolge der Gegenstände ist gleichgültig
        scaled = F.copy()
        scaled[:, 1] *= 10
        assert np.array_equal(A.classify_points(scaled), cls)                           # Einheit des zweiten Ziels ändert die Klassen nicht

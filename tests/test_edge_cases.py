"""Randfälle, an denen Kernroutinen erfahrungsgemäß brechen (DEMO-PLAYBOOK §12): n = 1, n = 2, eine einzige Frontpunkt, alle Profite gleich, Kapazität 0, R = 3."""

import numpy as np

import prd_algorithm as A
import prd_evaluation as ev
import prd_scenario as S
from conftest import as_tuples, brute_force_front
from prd_scenario import Instance


def _front(inst):
    return A.front_dp_fast(*inst.arrays(), inst.cap)


def test_single_item():
    inst = Instance((3,), (5,), (7,), 1)       # Kapazität 1 < Ladevolumen 3: nichts passt außer der leeren Auswahl
    assert as_tuples(_front(inst)) == [(0, 0)]
    inst = Instance((3,), (5,), (7,), 3)
    assert as_tuples(_front(inst)) == [(5, 7)]
    info = A.analyse_front(_front(inst))
    assert (info["size"], info["corners"], info["unsupported"], info["calls"]) == (1, 1, 0, 2)   # E = 1: zwei Aufrufe


def test_exactly_two_items():
    """n = 2: Gegenstand 1 (4, 1), Gegenstand 2 (1, 4), beide passen nicht zugleich: Front (4, 1), (1, 4); beide Ecken, keine nicht unterstützten."""
    inst = Instance((2, 2), (4, 1), (1, 4), 2)
    F = _front(inst)
    assert as_tuples(F) == [(1, 4), (4, 1)]
    info = A.analyse_front(F)
    assert (info["corners"], info["unsupported"], info["calls"]) == (2, 0, 3)
    both = Instance((1, 1), (4, 1), (1, 4), 2)
    assert as_tuples(_front(both)) == [(5, 5)]  # beide passen: ein Punkt dominiert alles


def test_front_with_one_point_all_profits_equal():
    inst = Instance((1, 2, 3, 4), (5, 5, 5, 5), (5, 5, 5, 5), 5)
    assert as_tuples(_front(inst)) == brute_force_front(inst)
    assert len(_front(inst)) == 1
    assert len(A.dichotomic_calls(_front(inst))) == 2


def test_capacity_zero():
    inst = Instance((2, 3), (4, 6), (6, 4), 0)
    assert as_tuples(_front(inst)) == [(0, 0)] and as_tuples(A.enumerate_front(*inst.arrays(), 0)) == [(0, 0)]


def test_capacity_exactly_total_weight_takes_everything():
    inst = Instance((1, 2, 3), (4, 5, 6), (1, 1, 1), 6)       # Kapazität = Summe der Ladevolumen: die Grenze gilt inklusive
    assert as_tuples(_front(inst)) == [(15, 3)]


def test_R_equal_3_uses_noise_width_1():
    """R = 3 gehört nicht zu den Reglern (Rauschen ⌊3/10⌋ = 0 hätte p2 = 4 − p1 ohne Streuung ergeben); als Randfall gilt k = 1."""
    assert S.noise_width(3) == 1 and S.noise_width(10) == 1 and S.noise_width(100) == 10 and S.noise_width(11) == 2
    inst = S.generate_instance(40, "gegenläufig", 3, 0)
    assert all(1 <= v <= 3 for v in inst.p1 + inst.p2)
    assert any(p2 != 4 - p1 for p1, p2 in zip(inst.p1, inst.p2))     # das Rauschen wirkt


def test_constructed_family_edge_sizes():
    for n in (1, 2, 3):
        inst = S.worst_case_instance(n)
        F = _front(inst)
        assert np.array_equal(F, A.enumerate_front(*inst.arrays(), inst.cap))
    assert len(_front(S.worst_case_instance(2))) == 2


def test_effective_n_caps_the_construction_and_fixes_the_hand_instance():
    import prd_constants as C

    assert ev.Settings().special == C.SPECIAL_HAND
    assert S.effective_n(C.SPECIAL_HAND, 60) == 4 and S.effective_n(C.SPECIAL_CONSTRUCT, 60) == 16 and S.effective_n(C.SPECIAL_CONSTRUCT, 6) == 6
    assert S.effective_n(C.SPECIAL_RANDOM, 60) == 60

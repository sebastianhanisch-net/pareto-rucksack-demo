"""Gemeinsame Fixtures: die Handbeispiele, an denen jede Einheit von Hand geprüft wird (DEMO-PLAYBOOK §1b), und die unabhängigen Prüfer der Tests."""

import itertools
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from prd_scenario import Instance  # noqa: E402

H1_FRONT = [(6, 15), (7, 14), (11, 11), (14, 7), (15, 6)]


@pytest.fixture
def h1():
    """Handbeispiel H1: vier Sendungen mit Ladevolumen 1, höchstens zwei passen; (Erlös, Pünktlichkeit) a (9, 1), b (1, 9), c (6, 5), d (5, 6).
    Paare: ab (10, 10), ac (15, 6), ad (14, 7), bc (7, 14), bd (6, 15), cd (11, 11); (10, 10) ist von (11, 11) dominiert."""
    return Instance((1, 1, 1, 1), (9, 1, 6, 5), (1, 9, 5, 6), 2)


def brute_force_vectors(inst) -> dict:
    """Unabhängige Wahrheit in reinem Python (itertools, keine Funktion der Demo): Zielvektor -> Zahl der zulässigen Teilmengen, die ihn liefern."""
    out: dict = {}
    for r in range(inst.n + 1):
        for sub in itertools.combinations(range(inst.n), r):
            if sum(inst.w[i] for i in sub) <= inst.cap:
                v = (sum(inst.p1[i] for i in sub), sum(inst.p2[i] for i in sub))
                out[v] = out.get(v, 0) + 1
    return out


def brute_force_front(inst) -> list:
    """Nicht dominierte Zielvektoren aus brute_force_vectors, nach Erlös aufsteigend (Definition: kein anderer Vektor ist in beiden Zielen mindestens so gut)."""
    vecs = list(brute_force_vectors(inst))
    front = [v for v in vecs if not any(u != v and u[0] >= v[0] and u[1] >= v[1] for u in vecs)]
    return sorted(front)


def supported_by_definition(front: list, j: int) -> bool:
    """Definition von „unterstützt“ ohne die Hülle der Demo: Es gibt ein rationales λ in (0, 1), für das der Punkt j die Gewichtssumme über die Front maximiert.
    Kandidaten für λ sind die Mitten zwischen allen Gleichstandsstellen der Paare, dazu die Gleichstandsstellen selbst (Gleichstand ist erlaubt)."""
    breaks = {Fraction(0), Fraction(1)}
    for (a1, a2), (b1, b2) in itertools.combinations(front, 2):
        d = (a1 - b1) - (a2 - b2)
        if d != 0:
            t = Fraction(-(a2 - b2), d)
            if 0 < t < 1:
                breaks.add(t)
    pts = sorted(breaks)
    cands = list(pts[1:-1]) + [(x + y) / 2 for x, y in zip(pts, pts[1:])]
    q = front[j]
    for lam in cands:
        val = lam * q[0] + (1 - lam) * q[1]
        if all(val >= lam * r[0] + (1 - lam) * r[1] for r in front):
            return True
    return False


def as_tuples(F: np.ndarray) -> list:
    return [(int(x), int(y)) for x, y in F]

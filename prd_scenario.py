"""Szenario: Instanzen des biobjektiven Rucksacks (alle Daten erfunden).

Anwendungsbeispiel (Logistik): Gegenstände sind Sendungen mit Ladevolumen w, die in einen Laderaum der Kapazität ⌊Σw / 2⌋ passen sollen. Zwei Ziele, beide
werden maximiert: Erlös p1 und Pünktlichkeitsgewinn p2. Die Zahlen sind ganzzahlig, damit „gleicher Zielvektor“ eindeutig ist und |Front| ≤ Spanne der Zielwerte + 1 gilt.

Familien (ein Wort je Familie, so auch in README und App): unkorreliert (p1, p2 unabhängig), gegenläufig (p2 = R + 1 − p1 + Rauschen, negativ korreliert),
gleichläufig (p2 = p1 + Rauschen, positiv korreliert; nur Gegenprobe). Rauschen gleichverteilt auf −k..k mit k = ⌈R/10⌉, auf 1..R beschnitten.
Dazu das Handbeispiel H1 (vier Sendungen, von Hand nachrechenbar) und die konstruierte Familie (Gewicht 1, Zweierpotenzen), deren Front C(n, n/2) Punkte hat.

Jede Einheit ist eine reine Funktion (DEMO-PLAYBOOK §1b): kein versteckter Zustand, Zufall nur über den SplitMix64-Generator aus `prd_rng.py`."""

from dataclasses import dataclass

import numpy as np

import prd_constants as C
from prd_rng import SplitMix64


@dataclass(frozen=True)
class Instance:
    """Eine Rucksackinstanz: Ladevolumen w, Erlös p1, Pünktlichkeitsgewinn p2 (alle ganzzahlig), Kapazität cap."""

    w: tuple[int, ...]
    p1: tuple[int, ...]
    p2: tuple[int, ...]
    cap: int

    @property
    def n(self) -> int:
        return len(self.w)

    def arrays(self):
        """(w, p1, p2) als int64-Arrays für die Rechnung."""
        return (np.array(self.w, dtype=np.int64), np.array(self.p1, dtype=np.int64), np.array(self.p2, dtype=np.int64))


def _randint(rng: SplitMix64, lo: int, hi: int) -> int:
    """Gleichverteilte Ganzzahl in lo..hi (inklusive)."""
    return lo + int(rng.random() * (hi - lo + 1))


def instance_seed(n: int, fam: str, R: int, inst: int) -> int:
    """Zufalls-Seed der Instanz aus (n, Familie, R, Instanznummer); Python-`hash()` ist dafür nie geeignet (je Prozess gesalzen)."""
    return (0xC0FFEE << 36) ^ (n << 28) ^ (C.FAMILY_CODE[fam] << 24) ^ (R << 8) ^ inst


def noise_width(R: int) -> int:
    """Halbbreite k des Rauschens: ⌈R/10⌉, mindestens 1."""
    return max(1, (R + 9) // 10)


def generate_instance(n: int, fam: str, R: int, inst: int) -> Instance:
    """Zufallsinstanz der Familie `fam` (C.FAMILIES) mit Wertebereich R und Instanznummer inst: Gewichte U{1..20}, p1 U{1..R}, p2 je nach Familie."""
    rng = SplitMix64(instance_seed(n, fam, R, inst))
    w = [_randint(rng, 1, C.WEIGHT_MAX) for _ in range(n)]
    p1 = [_randint(rng, 1, R) for _ in range(n)]
    k = noise_width(R)
    p2 = []
    for i in range(n):
        d = _randint(rng, -k, k)
        if fam == "unkorreliert":
            p2.append(_randint(rng, 1, R))
        elif fam == "gleichläufig":
            p2.append(min(R, max(1, p1[i] + d)))
        else:  # gegenläufig
            p2.append(min(R, max(1, R + 1 - p1[i] + d)))
    return Instance(tuple(w), tuple(p1), tuple(p2), sum(w) // 2)


def hand_instance() -> Instance:
    """Handbeispiel H1: vier Sendungen a, b, c, d mit Ladevolumen 1, höchstens zwei passen. (Erlös, Pünktlichkeit): a (9, 1), b (1, 9), c (6, 5), d (5, 6)."""
    return Instance((1, 1, 1, 1), (9, 1, 6, 5), (1, 9, 5, 6), 2)


def worst_case_instance(n: int, D: int = 0, inst: int = 0) -> Instance:
    """Konstruierte Familie: Gewicht 1, Kapazität ⌊n/2⌋, p1 = M·2^i, p2 = M·(2^n − 2^i) + d_i mit Störung d_i ∈ 0..D und M = 2·⌊n/2⌋·D + 1.

    Ohne Störung (D = 0, M = 1) liegen alle Teilmengen der Größe ⌊n/2⌋ auf der Geraden p1 + p2 = ⌊n/2⌋·2^n: Front C(n, ⌊n/2⌋) Punkte, zwei Ecken.
    Die Störung (M ist so groß, dass die Summe der d_i den Abstand zweier Zweierpotenzen nicht überholt) lässt die Frontgröße gleich und hebt die Punkte
    fast alle ins Innere der Hülle."""
    k = n // 2
    M = 2 * k * D + 1
    rng = SplitMix64((0xBADC0DE << 24) ^ (n << 8) ^ inst)
    d = [_randint(rng, 0, D) if D > 0 else 0 for _ in range(n)]
    p1 = tuple(M * 2**i for i in range(n))
    p2 = tuple(M * (2**n - 2**i) + d[i] for i in range(n))
    return Instance((1,) * n, p1, p2, k)


def effective_n(special: str, n: int) -> int:
    """Zahl der Gegenstände, mit der wirklich gerechnet wird: Handbeispiel 4, konstruierte Familie höchstens C.CONSTRUCT_N_MAX, sonst n."""
    if special == C.SPECIAL_HAND:
        return 4
    if special == C.SPECIAL_CONSTRUCT:
        return min(n, C.CONSTRUCT_N_MAX)
    return n


def build_instance(special: str, fam: str, R: int, n: int, seed: int) -> Instance:
    """Die Instanz der Seitenleiste: Sonderfall (Handbeispiel, konstruierte Familie) oder Zufallsinstanz."""
    if special == C.SPECIAL_HAND:
        return hand_instance()
    if special == C.SPECIAL_CONSTRUCT:
        return worst_case_instance(effective_n(special, n), 0, 0)
    return generate_instance(n, fam, R, seed)

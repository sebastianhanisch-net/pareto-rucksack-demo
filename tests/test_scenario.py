"""Instanzerzeuger und Zufallsquelle: Kopier-Test für `prd_rng.py`, Eigenschaften der Familien, Aufbau von Handbeispiel und konstruierter Familie."""

import hashlib
from pathlib import Path

import numpy as np

import prd_constants as C
import prd_rng
import prd_scenario as S

ROOT = Path(__file__).resolve().parent.parent
# SHA-256 des Quelltexts von prd_rng.py (Zeilenenden auf \n normalisiert) = tools/templates/rng_splitmix64_exact.py des Website-Repos, unverändert kopiert.
RNG_SHA256 = "d69b2b2fd67c1234cc0d79249676a662a2189d02803eea7d2edfb04b7a505a3f"
TEMPLATE = ROOT.parent / "sebastianhanisch-website" / "tools" / "templates" / "rng_splitmix64_exact.py"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def test_rng_copy_is_unchanged():
    assert _sha(ROOT / "prd_rng.py") == RNG_SHA256
    if TEMPLATE.exists():   # nur dort, wo das Website-Repo neben der Demo liegt
        assert _sha(TEMPLATE) == RNG_SHA256


def test_splitmix64_reference_values():
    """Bekannte Referenzfolge von SplitMix64 mit Zufalls-Seed 0 (Vigna): 0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4, 0x06C45D188009454F."""
    r = prd_rng.SplitMix64(0)
    assert [r.next_u64() for _ in range(3)] == [0xE220A8397B1DCDAF, 0x6E789E6AA1B965F4, 0x06C45D188009454F]


def test_instances_are_deterministic_and_inside_the_ranges():
    for fam in C.FAMILIES:
        for R in C.R_CHOICES:
            a = S.generate_instance(30, fam, R, 7)
            assert a == S.generate_instance(30, fam, R, 7) and a != S.generate_instance(30, fam, R, 8)
            assert all(1 <= x <= C.WEIGHT_MAX for x in a.w) and all(1 <= x <= R for x in a.p1 + a.p2)
            assert a.cap == sum(a.w) // 2 and a.n == 30


def test_family_names_set_the_sign_of_the_correlation():
    corr = {}
    for fam in C.FAMILIES:
        inst = S.generate_instance(100, fam, 100, 3)
        corr[fam] = float(np.corrcoef(inst.p1, inst.p2)[0, 1])
    assert corr["gegenläufig"] < -0.8 and corr["gleichläufig"] > 0.8 and abs(corr["unkorreliert"]) < 0.3


def test_instance_seed_does_not_depend_on_python_hash():
    """Der Seed ist eine Formel aus ganzen Zahlen (Python-hash() ist je Prozess gesalzen): gleiche Eingabe, gleicher Wert, und jeder Parameter geht ein."""
    base = S.instance_seed(12, "gegenläufig", 100, 5)
    assert base == (0xC0FFEE << 36) ^ (12 << 28) ^ (3 << 24) ^ (100 << 8) ^ 5
    assert len({base, S.instance_seed(13, "gegenläufig", 100, 5), S.instance_seed(12, "unkorreliert", 100, 5), S.instance_seed(12, "gegenläufig", 10, 5),
                S.instance_seed(12, "gegenläufig", 100, 6)}) == 5


def test_hand_instance_is_h1():
    h = S.hand_instance()
    assert (h.w, h.p1, h.p2, h.cap) == ((1, 1, 1, 1), (9, 1, 6, 5), (1, 9, 5, 6), 2)


def test_worst_case_instance_structure():
    inst = S.worst_case_instance(6)
    assert inst.w == (1,) * 6 and inst.cap == 3 and inst.p1 == (1, 2, 4, 8, 16, 32) and inst.p2 == (63, 62, 60, 56, 48, 32)
    assert all(a + b == 64 for a, b in zip(inst.p1, inst.p2))   # je Sendung ist Erlös + Pünktlichkeit = 2^n
    d =S.worst_case_instance(6, 3, 2)
    M = 2 * 3 * 3 + 1
    assert d.p1 == tuple(M * 2**i for i in range(6))
    assert all(0 <= p2 - M * (64 - 2**i) <= 3 for i, p2 in enumerate(d.p2))
    assert S.worst_case_instance(6, 3, 2) == d


def test_production_modules_do_not_use_python_hash_or_global_random():
    for path in ROOT.glob("prd_*.py"):
        text = path.read_text(encoding="utf-8")
        assert " hash(" not in text and "(hash(" not in text, path.name
        if path.name not in ("prd_presets.py",):   # prd_presets würfelt nur den Zufalls-Seed-Knopf der Seitenleiste
            assert "import random" not in text and "np.random" not in text, path.name

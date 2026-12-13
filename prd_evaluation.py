"""Kennzahlen, eingefrorene Messreihen und Verdikte (reine Funktionen: `verdict_*` gibt (Art, Text) zurück, die App ruft st.<Art>(Text)).

Zähleinheiten (nie vermischen): Punkte der Front (verschiedene nicht dominierte Zielvektoren); Aufrufe der Gewichtssumme (ein Aufruf = ein Maximum einer
Gewichtung über alle zulässigen Teilmengen); Teilmengen (Lösungen) je Frontvektor; Instanzen. Sekunden stehen nirgends in einem Verdikt.

Eingefrorene Zahlen (`prd_frozen.json`) erzeugt `tools/prd_make_tables.py`; jede Zeile ist ein Messwert je Instanz, Mittel und Mediane rechnet die App daraus."""

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

import prd_algorithm as A
import prd_constants as C
import prd_scenario as S


# --- Format ------------------------------------------------------------------------------------------------------------------------------------


def comma(x: float, d: int = 2) -> str:
    """Zahl mit Dezimalkomma."""
    return f"{x:.{d}f}".replace(".", ",")


def fmt_int(x: int) -> str:
    """Ganze Zahl mit Leerzeichen als Tausendertrenner (12 870)."""
    return f"{int(x):,}".replace(",", " ")


def fmt_median(x: float) -> str:
    """Median: ganze Zahl ohne Nachkommastelle, sonst eine Stelle."""
    return fmt_int(int(x)) if float(x).is_integer() else comma(x, 1)


# --- Einstellungen und Analyse einer Instanz ----------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Settings:
    special: str = C.DEFAULT_SPECIAL
    fam: str = C.DEFAULT_FAMILY
    R: int = C.DEFAULT_R
    n: int = C.DEFAULT_N
    seed: int = C.DEFAULT_SEED


@dataclass(frozen=True)
class Analysis:
    settings: Settings
    inst: S.Instance
    front: np.ndarray        # (m, 2), p1 aufsteigend
    classes: np.ndarray      # 0 Ecke, 1 unterstützt auf Kante, 2 nicht unterstützt
    size: int
    corners: int
    edge: int
    unsupported: int
    calls: tuple             # Aufrufe der dichotomischen Gewichtssumme: (a, b, Index, neu?)

    @property
    def share(self) -> float:
        return self.unsupported / self.size


def analyse(settings: Settings) -> Analysis:
    """Instanz bauen, Front mit der schnellen DP rechnen, Klassen und dichotomische Gewichtssumme bestimmen."""
    inst = S.build_instance(settings.special, settings.fam, settings.R, settings.n, settings.seed)
    w, p1, p2 = inst.arrays()
    F = A.front_dp_fast(w, p1, p2, inst.cap)
    info = A.analyse_front(F)
    calls = tuple(A.dichotomic_calls(F))
    return Analysis(settings, inst, F, info["classes"], info["size"], info["corners"], info["edge"], info["unsupported"], calls)


def check_against_enumeration(inst: S.Instance, F: np.ndarray) -> bool:
    """Kontrolle der DP gegen die Aufzählung aller Teilmengen (nur n ≤ C.ENUM_LIMIT)."""
    w, p1, p2 = inst.arrays()
    return bool(np.array_equal(F, A.enumerate_front(w, p1, p2, inst.cap)))


# --- Messzeilen je Instanz (Quelle der eingefrorenen Zahlen) -------------------------------------------------------------------------------------


def front_row(fam: str, R: int, n: int, inst: int) -> tuple[int, int, int, int]:
    """(Frontgröße, Ecken, Kantenpunkte, Aufrufe der dichotomischen Gewichtssumme) einer Zufallsinstanz; nicht unterstützt = Größe − Ecken − Kantenpunkte."""
    w, p1, p2 = S.generate_instance(n, fam, R, inst).arrays()
    cap = int(w.sum() // 2)
    F = A.front_dp_fast(w, p1, p2, cap)
    cls = A.classify_points(F)
    return len(F), int(np.sum(cls == A.CLASS_CORNER)), int(np.sum(cls == A.CLASS_EDGE)), len(A.dichotomic_calls(F))


def ties_row(n: int, fam: str, R: int, inst: int) -> tuple[int, int, int]:
    """(Frontvektoren, Lösungen insgesamt, Frontvektoren mit mindestens zwei Lösungen) durch Aufzählung."""
    w, p1, p2 = S.generate_instance(n, fam, R, inst).arrays()
    F, cnt = A.solution_counts(w, p1, p2, int(w.sum() // 2))
    return len(F), int(cnt.sum()), int(np.sum(cnt >= 2))


def construct_row(n: int, D: int, inst: int) -> tuple[int, int, int]:
    """(Frontgröße, Ecken, Kantenpunkte) der konstruierten Familie; D = 0 ungestört."""
    c = S.worst_case_instance(n, D, inst)
    w, p1, p2 = c.arrays()
    F = A.front_dp_fast(w, p1, p2, c.cap)
    cls = A.classify_points(F)
    return len(F), int(np.sum(cls == A.CLASS_CORNER)), int(np.sum(cls == A.CLASS_EDGE))


# --- Eingefrorene Messreihen -------------------------------------------------------------------------------------------------------------------


@lru_cache(maxsize=1)
def load_frozen() -> dict:
    with open(Path(__file__).with_name(C.FROZEN_FILE), encoding="utf-8") as f:
        return json.load(f)


def cell_key(fam: str, R: int, n: int) -> str:
    return f"{fam}|{R}|{n}"


def summarize_cell(rows: dict) -> dict:
    """Kennzahlen einer Zelle aus den Messzeilen {"F": [...], "E": [...], "K": [...], "C": [...]} (je Instanz ein Eintrag)."""
    F = np.array(rows["F"], dtype=float)
    E = np.array(rows["E"], dtype=float)
    K = np.array(rows["K"], dtype=float)
    C_ = np.array(rows["C"], dtype=float)
    U = F - E - K
    return {
        "calls_formula": int(np.sum(C_ == np.where(E == 1, 2, 2 * E - 1))), "calls_mean": float(C_.mean()),
        "count": len(F), "mean": float(F.mean()), "median": float(np.median(F)), "min": int(F.min()), "max": int(F.max()),
        "share_mean": float(np.mean(U / F)), "share_pooled": float(U.sum() / F.sum()),
        "corners_mean": float(E.mean()), "edge_share_mean": float(np.mean(K / F)),
        "without_unsupported": float(np.mean(U == 0)), "with_edge": int(np.sum(K > 0)),
    }


def frozen_cell(fam: str, R: int, n: int, block: str = "cells") -> dict:
    """Kennzahlen der eingefrorenen Zelle (Familie, R, n); block "cells" = Instanznummern 0 bis 99, "check" = 1000 bis 1099 (n ≤ 50)."""
    return summarize_cell(load_frozen()[block][cell_key(fam, R, n)])


def frozen_band(fam: str, R: int) -> list[dict]:
    """Zellen über alle eingefrorenen n (aufsteigend), je mit "n" ergänzt."""
    return [dict(frozen_cell(fam, R, n), n=n) for n in C.FROZEN_N]


def summarize_ties(rows: dict) -> dict:
    nv = np.array(rows["nv"], dtype=float)
    ns = np.array(rows["ns"], dtype=float)
    nm = np.array(rows["nm"], dtype=float)
    return {"count": len(nv), "share_mean": float(np.mean(nm / nv)), "per_vector": float(ns.sum() / nv.sum()), "with_tie": int(np.sum(nm > 0))}


def frozen_ties(fam: str, R: int, n: int) -> dict:
    return summarize_ties(load_frozen()["ties"][cell_key(fam, R, n)])


def frozen_construct(n: int, disturbed: bool) -> dict:
    """Konstruierte Familie, n gerade: Frontgröße je Lauf, Ecken, Kantenpunkte; gestört = D 3 mit mehreren Störungen."""
    rows = load_frozen()["construct"]["disturbed" if disturbed else "plain"][str(n)]
    F = np.array(rows["F"], dtype=float)
    E = np.array(rows["E"], dtype=float)
    K = np.array(rows["K"], dtype=float)
    U = F - E - K
    share = U / F
    return {"runs": len(F), "size": int(F[0]), "corners_mean": float(E.mean()), "unsupported_mean": float(U.mean()),
            "share_mean": float(share.mean()), "share_min": float(share.min()), "share_max": float(share.max())}


# --- Verdikte -----------------------------------------------------------------------------------------------------------------------------------


def verdict_front_size(fam: str, R: int, s50: dict, s100: dict) -> tuple[str, str]:
    """Experiment 1: Frontgröße bei n = 50 und 100 für die gewählte Familie (Zellen aus frozen_cell)."""
    if s100["mean"] >= 20:
        return "success", (
            f"Familie {fam}, R = {R}, n = 50: im Mittel {comma(s50['mean'], 1)} Punkte ({s50['count']} Instanzen, Median {fmt_median(s50['median'])}, "
            f"größte {fmt_int(s50['max'])}); n von 50 auf 100: Faktor {comma(s100['mean'] / s50['mean'], 1)} ({comma(s100['mean'], 1)} im Mittel).")
    return "info", (
        f"Familie {fam}, R = {R}: die Front bleibt klein, {comma(s50['mean'], 1)} Punkte im Mittel bei n = 50 und {comma(s100['mean'], 1)} bei n = 100 "
        f"(je {s100['count']} Instanzen, größte bei n = 100: {fmt_int(s100['max'])}).")


def verdict_gewichtssumme(size: int, corners: int, edge: int, calls: int) -> tuple[str, str]:
    """Experiment 2, erste Zeile: was die dichotomische Gewichtssumme (Regel „größtes p1“ bei Gleichstand) von der Front dieser Instanz findet."""
    unsupported = size - corners - edge
    if unsupported == 0 and edge == 0:
        return "success", f"Alle {fmt_int(size)} Frontpunkte sind Ecken; {calls} Aufrufe der Gewichtssumme genügen."
    if unsupported == 0:
        return "warning", (f"Alle {fmt_int(size)} Frontpunkte sind unterstützt, aber nur {corners} sind Ecken; die {fmt_int(edge)} Punkte auf Kanten liefert die Gewichtssumme "
                           f"mit der Regel „größtes p1“ nie (hier {calls} Aufrufe, nur die {corners} Ecken).")
    text = f"Von {fmt_int(size)} Frontpunkten findet keine Gewichtung {fmt_int(unsupported)} ({comma(unsupported / size)}); {corners} Ecken, dichotomisch {calls} Aufrufe."
    if edge:
        text += f" {fmt_int(edge)} weitere Punkte liegen auf Kanten; die Regel „größtes p1“ liefert sie nie."
    return "info", text


def verdict_instances_without(fam: str, R: int, small: dict, large: dict) -> tuple[str, str]:
    """Experiment 2, zweite Zeile: Anteil der Instanzen, in denen kein Frontpunkt nicht unterstützt ist (kleinstes und größtes n der Tabelle, 100 Instanzen)."""
    return "info", (
        f"{fam}, R = {R}: {comma(small['without_unsupported'])} der Instanzen bei n = {small['n']} ohne nicht unterstützten Punkt, {comma(large['without_unsupported'])} "
        f"bei n = {large['n']} ({large['count']} Instanzen); „alle unterstützt“ heißt nicht „alle von der Gewichtssumme geliefert“ (Kanten).")


def verdict_construction(n: int, plain: dict, disturbed: dict, comparison: dict) -> tuple[str, str]:
    """Experiment 3: konstruierte Familie, ungestört und gestört, gegen die typische Familie gegenläufig, R = 100, n = 16 (je Instanz, 100 Instanzen)."""
    return "info", (
        f"n = {n}: {fmt_int(plain['size'])} Punkte; ungestört {fmt_int(round(plain['unsupported_mean']))} nicht unterstützt ({fmt_int(round(plain['corners_mean']))} Ecken); "
        f"gestört (D = {C.CONSTRUCT_D}, {disturbed['runs']} Störungen) Anteil nicht unterstützt {comma(disturbed['share_mean'], 3)} "
        f"({comma(disturbed['share_min'], 3)} bis {comma(disturbed['share_max'], 3)}); zum Vergleich gegenläufig R = 100, n = 16: "
        f"{comma(comparison['mean'], 1)} Punkte im Mittel, Anteil nicht unterstützt {comma(comparison['share_mean'])} (je Instanz, {comparison['count']} Instanzen).")


def verdict_ties(vectors: int, solutions: int, with_tie_vectors: int) -> tuple[str, str]:
    """Experiment 4, erste Zeile: Gleichstände der aktuellen Instanz (Aufzählung), Zähleinheit Teilmengen gegen Vektoren."""
    if with_tie_vectors == 0:
        return "info", f"Jeder der {fmt_int(vectors)} Frontvektoren hat genau eine Lösung: kein Gleichstand."
    return "success", (f"{comma(with_tie_vectors / vectors)} der Frontvektoren haben mehr als eine Lösung ({fmt_int(solutions)} Lösungen, {fmt_int(vectors)} Vektoren; "
                       f"{comma(solutions / vectors)} Lösungen je Vektor).")


def verdict_ties_band(fam: str, R: int, t16: dict, t20: dict) -> tuple[str, str]:
    """Experiment 4, zweite Zeile: eingefrorene Gleichstände (100 Instanzen, n = 16 und 20)."""
    def part(n: int, t: dict) -> str:
        return (f"n = {n}: {comma(t['share_mean'])} der Frontvektoren mit mehr als einer Lösung ({comma(t['per_vector'])} Lösungen je Vektor; "
                f"in {t['with_tie']} von {t['count']} Instanzen mindestens ein Gleichstand)")
    return "info", f"{fam}, R = {R}, {part(16, t16)}; {part(20, t20)}."


# --- Tabellen (Spalten als Listen von Texten, Dezimalkomma; jede Tabelle nennt Zähler, Nenner und Stichprobe in ihren Spaltenköpfen) ------------------------


def table_front_size(band: list[dict]) -> dict:
    """Tabelle Experiment 1: Frontgröße je n, 100 Instanzen."""
    return {
        "n": [r["n"] for r in band],
        "Instanzen": [r["count"] for r in band],
        "Punkte, Mittel": [comma(r["mean"], 1) for r in band],
        "Punkte, Median": [fmt_median(r["median"]) for r in band],
        "kleinste": [fmt_int(r["min"]) for r in band],
        "größte": [fmt_int(r["max"]) for r in band],
        "nicht unterstützt (Mittel je Instanz)": [comma(r["share_mean"]) for r in band],
        "nicht unterstützt (gepoolt: Summe ÷ Summe)": [comma(r["share_pooled"]) for r in band],
    }


def table_share(band: list[dict]) -> dict:
    """Tabelle Experiment 2: Klassen der Frontpunkte je n, 100 Instanzen."""
    return {
        "n": [r["n"] for r in band],
        "Ecken (Mittel je Instanz)": [comma(r["corners_mean"], 1) for r in band],
        "Kantenpunkte (Anteil, Mittel je Instanz)": [comma(r["edge_share_mean"], 3) for r in band],
        "Instanzen mit Kantenpunkt (von 100)": [r["with_edge"] for r in band],
        "nicht unterstützt (Mittel je Instanz)": [comma(r["share_mean"]) for r in band],
        "Instanzen ohne nicht unterstützten Punkt (Anteil)": [comma(r["without_unsupported"]) for r in band],
        "Instanzen mit 2E−1 Aufrufen (E ≥ 2; E = 1: 2 Aufrufe), von 100": [r["calls_formula"] for r in band],
    }


def table_construction(ns: list[int]) -> dict:
    """Tabelle Experiment 3: konstruierte Familie (ungestört, gestört) und die typische Familie gegenläufig, R = 100."""
    cols = {"n": [], "Punkte C(n, n/2)": [], "Ecken (ungestört)": [], "nicht unterstützt (ungestört)": [], "Anteil nicht unterstützt (gestört, 5 Störungen: Mittel, kleinster bis größter)": [],
            "gegenläufig R = 100: Punkte, Mittel (100 Instanzen)": [], "gegenläufig R = 100: Anteil nicht unterstützt (Mittel je Instanz)": []}
    for n in ns:
        plain = frozen_construct(n, False)
        cols["n"].append(n)
        cols["Punkte C(n, n/2)"].append(fmt_int(plain["size"]))
        cols["Ecken (ungestört)"].append(fmt_int(round(plain["corners_mean"])))
        cols["nicht unterstützt (ungestört)"].append(fmt_int(round(plain["unsupported_mean"])))
        key = str(n)
        if key in load_frozen()["construct"]["disturbed"]:
            d = frozen_construct(n, True)
            cols["Anteil nicht unterstützt (gestört, 5 Störungen: Mittel, kleinster bis größter)"].append(f"{comma(d['share_mean'], 3)} ({comma(d['share_min'], 3)} bis {comma(d['share_max'], 3)})")
        else:
            cols["Anteil nicht unterstützt (gestört, 5 Störungen: Mittel, kleinster bis größter)"].append("nicht gerechnet")
        if n in C.FROZEN_N:
            c = frozen_cell("gegenläufig", 100, n)
            cols["gegenläufig R = 100: Punkte, Mittel (100 Instanzen)"].append(comma(c["mean"], 1))
            cols["gegenläufig R = 100: Anteil nicht unterstützt (Mittel je Instanz)"].append(comma(c["share_mean"]))
        else:
            cols["gegenläufig R = 100: Punkte, Mittel (100 Instanzen)"].append("nicht gerechnet")
            cols["gegenläufig R = 100: Anteil nicht unterstützt (Mittel je Instanz)"].append("nicht gerechnet")
    return cols


def table_ties() -> dict:
    """Tabelle Experiment 4: Gleichstände nach Familie und R, n = 16 und 20, 100 Instanzen (Zufalls-Seeds 3000 bis 3099)."""
    cols = {"Familie, R": []}
    for n in C.TIES_N:
        cols[f"n = {n}: Frontvektoren mit ≥ 2 Lösungen (Mittel je Instanz)"] = []
        cols[f"n = {n}: Lösungen je Vektor (Summe ÷ Summe)"] = []
        cols[f"n = {n}: Instanzen mit Gleichstand (von 100)"] = []
    for fam in C.FAMILIES:
        for R in C.R_CHOICES:
            cols["Familie, R"].append(f"{fam}, R = {R}")
            for n in C.TIES_N:
                t = frozen_ties(fam, R, n)
                cols[f"n = {n}: Frontvektoren mit ≥ 2 Lösungen (Mittel je Instanz)"].append(comma(t["share_mean"], 3))
                cols[f"n = {n}: Lösungen je Vektor (Summe ÷ Summe)"].append(comma(t["per_vector"], 3))
                cols[f"n = {n}: Instanzen mit Gleichstand (von 100)"].append(t["with_tie"])
    return cols

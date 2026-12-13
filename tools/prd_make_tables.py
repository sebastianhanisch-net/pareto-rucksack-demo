"""Erzeugt prd_frozen.json: die vorgerechneten Messreihen der Demo (nichts davon rechnet die App live).

Aufruf (Python des Test-venv, höchstens ein Rechenprozess, OMP_NUM_THREADS=1):
    python tools/prd_make_tables.py --write                 # alles neu rechnen und schreiben (mehrere Minuten, n = 75 und 100 sind die teuren Zellen)
    python tools/prd_make_tables.py --write --part ties     # nur einen Teil: cells, check, ties oder construct (die anderen bleiben aus der Datei)
    python tools/prd_make_tables.py --check                 # alles neu rechnen und mit der Datei vergleichen (gleiche Rechenzeit wie --write)
    python tools/prd_make_tables.py --check --quick         # nur eine Stichprobe der Zellen (so ruft es tests/test_frozen.py auf)

Inhalt (je Instanz ein Messwert, die Kennzahlen rechnet die App daraus):
  cells      Zufallsfamilien: Familie, R in {10, 100}, n in FROZEN_N, Instanznummern 0 bis 99: Frontgröße F, Ecken E, Kantenpunkte K,
             Aufrufe C der dichotomischen Gewichtssumme
  check      Kontrollblock Instanznummern 1000 bis 1099 (n ≤ 50), gleiche Struktur
  ties       Gleichstände: n = 16 und 20, Instanznummern 3000 bis 3099: Frontvektoren nv, Lösungen ns, Vektoren mit mindestens zwei Lösungen nm
  construct  konstruierte Familie: ungestört (n = 4 bis 22, gerade) und gestört (D = 3, n = 4 bis 20, 5 Störungen): Frontgröße F, Ecken E, Kantenpunkte K

Die Zahlen sind ganze Zahlen aus exakter Rechnung (DP mit ganzen Zahlen, Hülle mit ganzzahligen Kreuzprodukten) und deshalb auf jeder Plattform gleich."""

import argparse
import json
import sys
import time
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import prd_constants as C  # noqa: E402
import prd_evaluation as ev  # noqa: E402

TARGET = ROOT / C.FROZEN_FILE
CONSTRUCT_PLAIN_N = tuple(range(4, 23, 2))
CONSTRUCT_DISTURBED_N = tuple(range(4, 21, 2))
CHECK_N_MAX = 50
QUICK_N = (8, 12, 16, 20, 30)
QUICK_INSTANCES = 100
QUICK_BIG = {40: 20, 50: 10, 75: 3, 100: 2}   # n: Zahl der ersten Instanzen, die die Stichprobe nachrechnet
CELLS = [(fam, R) for fam in C.FAMILIES for R in C.R_CHOICES]


def measure_cells(first: int, ns, count: int, progress=None) -> dict:
    out = {}
    for fam, R in CELLS:
        for n in ns:
            rows = [ev.front_row(fam, R, n, inst) for inst in range(first, first + count)]
            out[ev.cell_key(fam, R, n)] = {"F": [r[0] for r in rows], "E": [r[1] for r in rows], "K": [r[2] for r in rows], "C": [r[3] for r in rows]}
            if progress:
                progress(f"{first}.. {fam} R={R} n={n}")
    return out


def measure_ties(progress=None) -> dict:
    out = {}
    for fam, R in CELLS:
        for n in C.TIES_N:
            rows = [ev.ties_row(n, fam, R, inst) for inst in range(C.TIES_INSTANCE_START, C.TIES_INSTANCE_START + 100)]
            out[ev.cell_key(fam, R, n)] = {"nv": [r[0] for r in rows], "ns": [r[1] for r in rows], "nm": [r[2] for r in rows]}
            if progress:
                progress(f"ties {fam} R={R} n={n}")
    return out


def measure_construct(progress=None) -> dict:
    plain, disturbed = {}, {}
    for n in CONSTRUCT_PLAIN_N:
        f, e, k = ev.construct_row(n, 0, 0)
        assert f == comb(n, n // 2), (n, f)
        plain[str(n)] = {"F": [f], "E": [e], "K": [k]}
        if progress:
            progress(f"construct plain n={n}")
    for n in CONSTRUCT_DISTURBED_N:
        rows = [ev.construct_row(n, C.CONSTRUCT_D, s) for s in range(C.CONSTRUCT_RUNS)]
        assert all(r[0] == comb(n, n // 2) for r in rows), n
        disturbed[str(n)] = {"F": [r[0] for r in rows], "E": [r[1] for r in rows], "K": [r[2] for r in rows]}
        if progress:
            progress(f"construct disturbed n={n}")
    return {"plain": plain, "disturbed": disturbed}


def build(parts, progress=None) -> dict:
    data = {}
    if "cells" in parts:
        data["cells"] = measure_cells(0, C.FROZEN_N, C.FROZEN_INSTANCES, progress)
    if "check" in parts:
        data["check"] = measure_cells(C.FROZEN_CHECK_BLOCK, [n for n in C.FROZEN_N if n <= CHECK_N_MAX], C.FROZEN_INSTANCES, progress)
    if "ties" in parts:
        data["ties"] = measure_ties(progress)
    if "construct" in parts:
        data["construct"] = measure_construct(progress)
    return data


def write(parts) -> None:
    old = json.loads(TARGET.read_text(encoding="utf-8")) if TARGET.exists() else {}
    t0 = time.time()
    data = build(parts, progress=lambda s: print(f"{time.time() - t0:7.0f} s  {s}", flush=True))
    old.update(data)
    old["meta"] = {"erzeuger": "tools/prd_make_tables.py", "instanzen": C.FROZEN_INSTANCES, "n": list(C.FROZEN_N), "ties_n": list(C.TIES_N),
                   "construct_D": C.CONSTRUCT_D, "construct_runs": C.CONSTRUCT_RUNS}
    tmp = TARGET.with_suffix(".tmp")
    tmp.write_text(json.dumps(old, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n", encoding="utf-8")
    tmp.replace(TARGET)
    print(f"geschrieben: {TARGET} ({TARGET.stat().st_size} Byte), {time.time() - t0:.0f} s")


def check(quick: bool) -> int:
    """Rechnet neu und vergleicht mit der Datei; Rückgabe: Zahl der abweichenden Messreihen (0 = alles gleich)."""
    frozen = json.loads(TARGET.read_text(encoding="utf-8"))
    bad = n_checked = 0

    def compare(label, new, old):
        nonlocal bad, n_checked
        n_checked += 1
        if new != old:
            bad += 1
            print("ABWEICHUNG", label)

    if quick:
        for fam, R in CELLS:
            for n in QUICK_N:
                k = ev.cell_key(fam, R, n)
                cnt = QUICK_INSTANCES if n <= 30 else 5
                new = measure_cells_one(fam, R, n, 0, cnt)
                compare(f"cells {k}", new, {key: v[:cnt] for key, v in frozen["cells"][k].items()})
            for n, cnt in QUICK_BIG.items():
                k = ev.cell_key(fam, R, n)
                new = measure_cells_one(fam, R, n, 0, cnt)
                compare(f"cells {k}", new, {key: v[:cnt] for key, v in frozen["cells"][k].items()})
        for fam, R in CELLS:
            k = ev.cell_key(fam, R, 16)
            rows = [ev.ties_row(16, fam, R, inst) for inst in range(C.TIES_INSTANCE_START, C.TIES_INSTANCE_START + 20)]
            compare(f"ties {k}", {"nv": [r[0] for r in rows], "ns": [r[1] for r in rows], "nm": [r[2] for r in rows]}, {key: v[:20] for key, v in frozen["ties"][k].items()})
        sub = measure_construct_small()
        compare("construct klein", sub, {"plain": {n: frozen["construct"]["plain"][n] for n in sub["plain"]}, "disturbed": {n: frozen["construct"]["disturbed"][n] for n in sub["disturbed"]}})
    else:
        new = build(("cells", "check", "ties", "construct"), progress=lambda s: print(s, flush=True))
        for part, content in new.items():
            for key, rows in content.items() if part != "construct" else [(f"{kind}|{n}", rows) for kind, d in content.items() for n, rows in d.items()]:
                old_rows = frozen[part][key] if part != "construct" else frozen[part][key.split("|")[0]][key.split("|")[1]]
                compare(f"{part} {key}", rows, old_rows)
    print(f"{n_checked} Messreihen verglichen, {bad} Abweichungen")
    return bad


def measure_cells_one(fam: str, R: int, n: int, first: int, count: int) -> dict:
    rows = [ev.front_row(fam, R, n, inst) for inst in range(first, first + count)]
    return {"F": [r[0] for r in rows], "E": [r[1] for r in rows], "K": [r[2] for r in rows], "C": [r[3] for r in rows]}


def measure_construct_small() -> dict:
    plain = {str(n): {"F": [r[0]], "E": [r[1]], "K": [r[2]]} for n in (4, 8, 12) for r in [ev.construct_row(n, 0, 0)]}
    disturbed = {}
    for n in (4, 8):
        rows = [ev.construct_row(n, C.CONSTRUCT_D, s) for s in range(C.CONSTRUCT_RUNS)]
        disturbed[str(n)] = {"F": [r[0] for r in rows], "E": [r[1] for r in rows], "K": [r[2] for r in rows]}
    return {"plain": plain, "disturbed": disturbed}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    ap.add_argument("--part", choices=("cells", "check", "ties", "construct"), action="append")
    ap.add_argument("--quick", action="store_true", help="nur mit --check: Stichprobe statt aller Zellen")
    args = ap.parse_args()
    if args.write:
        write(tuple(args.part) if args.part else ("cells", "check", "ties", "construct"))
        return 0
    return 1 if check(args.quick) else 0


if __name__ == "__main__":
    sys.exit(main())

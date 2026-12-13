"""Kern der Demo (nur numpy und Standardbibliothek): die ganze Pareto-Front des biobjektiven Rucksacks und was die Gewichtssumme davon findet.

Jede Regel ist eine eigene Funktion mit expliziten Ein- und Ausgaben (DEMO-PLAYBOOK §1b), `analyse_front` ruft nur der Reihe nach auf.

Begriffe (beide Ziele werden maximiert; Zähleinheit jeweils dabei):
* Front = Menge der verschiedenen nicht dominierten Zielvektoren (Bildpunkte), nicht der Lösungen. Gleiche Vektoren zählen einmal.
* Unterstützt: es gibt ein Gewicht λ ∈ (0, 1), bei dem der Punkt λ·p1 + (1 − λ)·p2 über die Front maximiert (Gleichstand erlaubt).
  Drei Klassen je Frontpunkt: Ecke (Hüllenecke), unterstützt auf einer Kante (im Inneren einer Hüllenkante), nicht unterstützt (im Inneren der Hülle).
* Aufruf der Gewichtssumme: ein Maximum von a·p1 + b·p2 über alle zulässigen Teilmengen; bei Gleichstand gewinnt das größte p1.
  Damit liefert sie nur Ecken, nie einen Kantenpunkt."""

from fractions import Fraction

import numpy as np

CLASS_CORNER, CLASS_EDGE, CLASS_UNSUPPORTED = 0, 1, 2


# --- Dominanz und Front -------------------------------------------------------------------------------------------------------------------------


def pareto_filter(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Nicht dominierte Zielvektoren (Maximierung); gleiche Vektoren zählen einmal. Ergebnis (m, 2), nach p1 aufsteigend, damit p2 fallend."""
    order = np.lexsort((-B, -A))
    a, b = A[order], B[order]
    prev = np.concatenate(([-1], np.maximum.accumulate(b)[:-1]))
    keep = b > prev
    fa, fb = a[keep], b[keep]
    idx = np.argsort(fa, kind="stable")
    return np.stack([fa[idx], fb[idx]], axis=1)


def enumerate_all(w: np.ndarray, p1: np.ndarray, p2: np.ndarray, cap: int):
    """Alle zulässigen Teilmengen (Gewicht ≤ cap) als Arrays (Gewicht, p1, p2, Bitmaske), 2^n Teilmengen werden erzeugt: nur für kleine n."""
    W = np.zeros(1, dtype=np.int64)
    A = np.zeros(1, dtype=np.int64)
    B = np.zeros(1, dtype=np.int64)
    M = np.zeros(1, dtype=np.int64)
    for i in range(len(w)):
        W = np.concatenate([W, W + w[i]])
        A = np.concatenate([A, A + p1[i]])
        B = np.concatenate([B, B + p2[i]])
        M = np.concatenate([M, M + (1 << i)])
    sel = W <= cap
    return W[sel], A[sel], B[sel], M[sel]


def enumerate_front(w, p1, p2, cap) -> np.ndarray:
    """Wahrheit für kleine n: Front durch Aufzählung aller Teilmengen."""
    _, A, B, _ = enumerate_all(w, p1, p2, cap)
    return pareto_filter(A, B)


def front_dp_fast(w, p1, p2, cap) -> np.ndarray:
    """Schnelle Fassung der Nemhauser-Ullmann-DP: je Gegenstand wird die Liste verlängert und innerhalb gleichen Gewichts nach Dominanz gestrichen
    (genügt für die exakte Front; die Lehrbuch-Fassung `nu_lists` streicht über alle Gewichte und ist die Anzeige)."""
    W = np.zeros(1, dtype=np.int64)
    A = np.zeros(1, dtype=np.int64)
    B = np.zeros(1, dtype=np.int64)
    big = int(np.sum(p2)) + 2
    for i in range(len(w)):
        W2 = W + w[i]
        okm = W2 <= cap
        Wn = np.concatenate([W, W2[okm]])
        An = np.concatenate([A, A[okm] + p1[i]])
        Bn = np.concatenate([B, B[okm] + p2[i]])
        order = np.lexsort((-Bn, -An, Wn))
        Wn, An, Bn = Wn[order], An[order], Bn[order]
        gid = np.cumsum(np.concatenate(([0], (Wn[1:] != Wn[:-1]).astype(np.int64))))
        Bs = Bn + gid * big
        prev = np.concatenate(([-1], np.maximum.accumulate(Bs)[:-1]))
        keep = Bs > prev
        W, A, B = Wn[keep], An[keep], Bn[keep]
    return pareto_filter(A, B)


def textbook_dominates(s, t) -> bool:
    """Lehrbuch-Dominanz der Zustände (Gewicht, p1, p2): s dominiert t, wenn s verschieden ist, nicht schwerer und in beiden Zielen mindestens so gut."""
    return s != t and s[0] <= t[0] and s[1] >= t[1] and s[2] >= t[2]


def nu_lists(w, p1, p2, cap, dominates=textbook_dominates):
    """Lehrbuch-Nemhauser-Ullmann: je Gegenstand wird jeder Zustand mit und ohne ihn fortgeführt, dann streicht die Dominanz über (Gewicht, p1, p2).

    Rückgabe: (lists, cands). lists[0] ist die Anfangsliste [(0, 0, 0)], lists[i] die Liste nach Gegenstand i (Länge = len(lists[i])); cands[i - 1] ist die Zahl der
    Kandidaten vor dem Streichen bei Gegenstand i (Liste plus verlängerte Zustände, gleiche Zustände einmal). `dominates` ist austauschbar
    (der Selbsttest setzt eine absichtlich falsche Regel ein)."""
    states = [(0, 0, 0)]
    lists = [states]
    cands = []
    for i in range(len(w)):
        cand = set(states) | {(a + int(w[i]), b + int(p1[i]), c + int(p2[i])) for (a, b, c) in states if a + int(w[i]) <= cap}
        states = sorted(t for t in cand if not any(dominates(s, t) for s in cand))
        lists.append(states)
        cands.append(len(cand))
    return lists, cands


def front_of_states(states) -> np.ndarray:
    """Front (Zielvektoren) aus den Zuständen (Gewicht, p1, p2) der Lehrbuch-DP."""
    A = np.array([s[1] for s in states], dtype=np.int64)
    B = np.array([s[2] for s in states], dtype=np.int64)
    return pareto_filter(A, B)


# --- Hülle, Klassen, Gewichtsbereiche ----------------------------------------------------------------------------------------------------------


def _cross(a, b, c) -> int:
    return int((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))


def hull_chain(F: np.ndarray, strict: bool = True) -> list[int]:
    """Indizes der Frontpunkte auf dem oberen Hüllenrand (Ecken und Punkte im Inneren einer Kante); F nach p1 aufsteigend.
    strict=False lässt Kantenpunkte fallen: das ist der absichtlich falsche Selbsttest, nie die Anzeige."""
    st: list[int] = []
    for j in range(len(F)):
        while len(st) >= 2:
            cr = _cross(F[st[-2]], F[st[-1]], F[j])
            if cr > 0 or (cr == 0 and not strict):
                st.pop()
            else:
                break
        st.append(j)
    return st


def corners(F: np.ndarray, chain: list[int]) -> list[int]:
    """Indizes der Ecken: Anfang, Ende und jeder Kettenpunkt, an dem die Richtung knickt."""
    out = [chain[0]]
    for t in range(1, len(chain) - 1):
        if _cross(F[chain[t - 1]], F[chain[t]], F[chain[t + 1]]) != 0:
            out.append(chain[t])
    if len(chain) > 1:
        out.append(chain[-1])
    return out


def classify_points(F: np.ndarray) -> np.ndarray:
    """Klasse je Frontpunkt: 0 Ecke, 1 unterstützt auf Kante, 2 nicht unterstützt."""
    cls = np.full(len(F), CLASS_UNSUPPORTED, dtype=np.int8)
    chain = hull_chain(F)
    cls[chain] = CLASS_EDGE
    cls[corners(F, chain)] = CLASS_CORNER
    return cls


def support_interval(F: np.ndarray, j: int):
    """Definition von „unterstützt“, exakt mit Brüchen: das Intervall (lo, hi) der Gewichte λ ∈ [0, 1], für die F[j] das Maximum von λ·p1 + (1 − λ)·p2
    über alle Frontpunkte ist (Gleichstand erlaubt), oder None, wenn kein λ ∈ (0, 1) existiert (der Punkt ist nicht unterstützt)."""
    q = F[j]
    lo = hi = None
    for r in range(len(F)):
        if r == j:
            continue
        a = int(q[0] - F[r][0])
        b = int(q[1] - F[r][1])
        c = a - b
        if c > 0:
            t = Fraction(-b, c)
            lo = t if lo is None or t > lo else lo
        elif c < 0:
            t = Fraction(b, -c)
            hi = t if hi is None or t < hi else hi
        elif b < 0:
            return None
    lo2 = max(lo, Fraction(0)) if lo is not None else Fraction(0)
    hi2 = min(hi, Fraction(1)) if hi is not None else Fraction(1)
    if lo2 > hi2 or lo2 >= 1 or hi2 <= 0:
        return None
    return lo2, hi2


# --- Gewichtssumme --------------------------------------------------------------------------------------------------------------------------------


def scalar_best_on_front(F: np.ndarray, a: int, b: int) -> int:
    """Ein Aufruf der Gewichtssumme: Index des Frontpunkts mit größtem a·p1 + b·p2, bei Gleichstand der größte p1 (Gleichstandsregel der App).
    Das Maximum über alle zulässigen Teilmengen liegt immer auf der Front (a, b > 0), also genügt die Front."""
    val = a * F[:, 0] + b * F[:, 1]
    return int(np.nonzero(val == val.max())[0][-1])   # F ist nach p1 aufsteigend sortiert: der letzte Treffer hat das größte p1


def dichotomic_calls(F: np.ndarray):
    """Dichotomische Gewichtssumme: zwei lexikographische Endaufrufe, dann je Strecke zwischen zwei gefundenen Punkten ein Aufruf mit der Normalen der Strecke.

    Rückgabe: Liste der Aufrufe als (a, b, gefundener Index, neu gefunden?). Bei E ≥ 2 Ecken sind es 2E − 1 Aufrufe, bei E = 1 zwei."""
    big = int(F.max()) + 1
    calls: list[tuple[int, int, int, bool]] = []
    found: set[int] = set()

    def call(a: int, b: int) -> int:
        j = scalar_best_on_front(F, a, b)
        calls.append((a, b, j, j not in found))
        found.add(j)
        return j

    left = call(1, big)    # größtes p2, p1 nur als Zweitrang
    right = call(big, 1)   # größtes p1
    if left == right:
        return calls

    def rec(P: int, Q: int) -> None:  # P links (kleineres p1), Q rechts
        a = int(F[P][1] - F[Q][1])
        b = int(F[Q][0] - F[P][0])
        X = call(a, b)
        if a * int(F[X][0]) + b * int(F[X][1]) > a * int(F[P][0]) + b * int(F[P][1]):
            rec(P, X)
            rec(X, Q)

    rec(min(left, right), max(left, right))
    return calls


# --- Gleichstände -----------------------------------------------------------------------------------------------------------------------------------


def solution_counts(w, p1, p2, cap):
    """Front (Vektoren) und die Zahl der zulässigen Teilmengen je Frontvektor (Aufzählung, nur kleine n). Zähleinheit: Teilmengen, nicht Vektoren."""
    _, A, B, _ = enumerate_all(w, p1, p2, cap)
    F = pareto_filter(A, B)
    base = int(B.max()) + 1
    uk, cnt = np.unique(A * base + B, return_counts=True)
    pos = np.searchsorted(uk, F[:, 0] * base + F[:, 1])
    return F, cnt[pos]


# --- Zusammenfassung --------------------------------------------------------------------------------------------------------------------------------


def analyse_front(F: np.ndarray) -> dict:
    """Zahlen zu einer Front: Punkte, Klassen, nicht unterstützter Anteil, Aufrufe der dichotomischen Gewichtssumme."""
    cls = classify_points(F)
    E = int(np.sum(cls == CLASS_CORNER))
    K = int(np.sum(cls == CLASS_EDGE))
    U = int(np.sum(cls == CLASS_UNSUPPORTED))
    calls = dichotomic_calls(F)
    return {"size": len(F), "corners": E, "edge": K, "unsupported": U, "share": U / len(F), "calls": len(calls), "classes": cls}

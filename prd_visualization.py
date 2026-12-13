"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben.

Fronten bis rund C.SCATTER_MAX_POINTS Punkte werden vollständig gezeichnet; größere werden ausgedünnt (alle Hüllenpunkte bleiben, der Rest gleichmäßig nach Rang),
und die Abbildung sagt das in der Legende. Die Zahlen neben der Abbildung sind immer die der vollständigen Front."""

import numpy as np
import plotly.graph_objects as go

import prd_algorithm as A
import prd_constants as C


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=380):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.22), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def thin_indices(classes: np.ndarray, limit: int = C.SCATTER_MAX_POINTS) -> np.ndarray:
    """Indizes der gezeichneten Frontpunkte: höchstens `limit` plus alle Ecken und Kantenpunkte der Hülle, die übrigen gleichmäßig nach Rang."""
    m = len(classes)
    if m <= limit:
        return np.arange(m)
    hull = np.nonzero(classes != A.CLASS_UNSUPPORTED)[0]
    if len(hull) > limit // 2:
        hull = np.nonzero(classes == A.CLASS_CORNER)[0]
    rest = np.linspace(0, m - 1, limit - len(hull)).astype(int)
    return np.unique(np.concatenate([hull, rest]))


def build_front_plot(F, classes, subsets=None, selected=None, iso=None, call_order=None, height=380):
    """Streudiagramm der Front in drei Klassen mit Hülle (die Linie läuft durch die Ecken).

    subsets: (A, B) aller zulässigen Teilmengen (grau, nur kleine n); selected: Index des hervorgehobenen Punkts; iso: (a, b) Gewichtung der Geraden
    a·p1 + b·p2 = const durch den hervorgehobenen Punkt; call_order: {Index: laufende Nummer des ersten Aufrufs} der dichotomischen Suche."""
    fig = go.Figure()
    if subsets is not None:
        a, b = subsets
        pts = np.unique(np.stack([a, b], axis=1), axis=0)
        fig.add_trace(go.Scatter(x=pts[:, 0], y=pts[:, 1], mode="markers", marker=dict(size=5, color=C.COLOR_OTHER), name="zulässige Teilmengen (verschiedene Zielvektoren)",
                                 hovertemplate="Erlös %{x}, Pünktlichkeit %{y}<extra></extra>"))
    corner_idx = np.nonzero(classes == A.CLASS_CORNER)[0]
    if len(corner_idx) >= 2:
        fig.add_trace(go.Scatter(x=F[corner_idx, 0], y=F[corner_idx, 1], mode="lines", line=dict(color="rgba(120,120,120,0.8)", width=1.5, dash="dot"),
                                 name="Hülle", hoverinfo="skip"))
    shown = thin_indices(classes)
    thinned = len(shown) < len(F)
    for cls, name, color in zip((A.CLASS_CORNER, A.CLASS_EDGE, A.CLASS_UNSUPPORTED), C.CLASS_NAMES, C.CLASS_COLORS):
        idx = shown[classes[shown] == cls]
        label = name + (" (ausgedünnt gezeichnet)" if thinned and cls == A.CLASS_UNSUPPORTED else "")
        fig.add_trace(go.Scatter(x=F[idx, 0], y=F[idx, 1], mode="markers", marker=dict(size=9 if cls == A.CLASS_CORNER else 7, color=color), name=label,
                                 hovertemplate="Erlös %{x}, Pünktlichkeit %{y}<extra>" + name + "</extra>"))
    xs = [int(F[:, 0].min()), int(F[:, 0].max())]
    if iso is not None and selected is not None:
        ia, ib = iso
        q = F[selected]
        const = ia * int(q[0]) + ib * int(q[1])
        fig.add_trace(go.Scatter(x=xs, y=[(const - ia * x) / ib for x in xs], mode="lines", line=dict(color=C.COLOR_LINE, width=2), name="Gerade gleichen Werts der Gewichtung",
                                 hoverinfo="skip"))
    if selected is not None:
        q = F[selected]
        fig.add_trace(go.Scatter(x=[int(q[0])], y=[int(q[1])], mode="markers", marker=dict(size=16, color="rgba(0,0,0,0)", line=dict(color=C.COLOR_LINE, width=3)),
                                 name="gewählter Punkt", hoverinfo="skip"))
    if call_order:
        idxs = sorted(call_order, key=call_order.get)
        fig.add_trace(go.Scatter(x=[int(F[j][0]) for j in idxs], y=[int(F[j][1]) for j in idxs], mode="text", text=[str(call_order[j]) for j in idxs], textposition="top center",
                                 name="Nummer des Aufrufs, der den Punkt findet", hoverinfo="skip"))
    pad_x = max(1, int(0.05 * (xs[1] - xs[0])))
    ys = [int(F[:, 1].min()), int(F[:, 1].max())]
    pad_y = max(1, int(0.08 * (ys[1] - ys[0])))
    if subsets is not None:
        ys = [min(ys[0], int(subsets[1].min())), max(ys[1], int(subsets[1].max()))]
        xs = [min(xs[0], int(subsets[0].min())), max(xs[1], int(subsets[0].max()))]
    fig.update_xaxes(title_text="Erlös p1 (maximieren)", range=[xs[0] - pad_x, xs[1] + pad_x])
    fig.update_yaxes(title_text="Pünktlichkeitsgewinn p2 (maximieren)", range=[ys[0] - pad_y, ys[1] + pad_y])
    return _base(fig, height)


def build_lists_chart(cands, lens):
    """Listenlänge je Gegenstand: behaltene Zustände und gestrichene (Kandidaten minus Liste danach), gestapelt."""
    items = [f"{i + 1}" for i in range(len(cands))]
    kept = list(lens)
    struck = [c - k for c, k in zip(cands, kept)]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=items, y=kept, name="Liste danach (Länge)", marker_color=C.COLOR_CORNER, hovertemplate="Gegenstand %{x}: Liste %{y}<extra></extra>"))
    fig.add_trace(go.Bar(x=items, y=struck, name="gestrichen (dominiert)", marker_color=C.COLOR_UNSUPPORTED, hovertemplate="Gegenstand %{x}: %{y} gestrichen<extra></extra>"))
    fig.update_layout(barmode="stack")
    fig.update_xaxes(title_text="nach Gegenstand Nr.", type="category")
    fig.update_yaxes(title_text="Zustände (Kandidaten)")
    return _base(fig, 300)


def build_size_band(rows, marker=None, key="Frontgröße"):
    """Frontgröße über n aus den eingefrorenen Zellen (Minimum bis Maximum, Median, Mittel; log-Achse), ohne Anpassungskurve; marker = (n, Größe) der eigenen Instanz."""
    xs = [r["n"] for r in rows]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs + xs[::-1], y=[r["max"] for r in rows] + [r["min"] for r in rows][::-1], fill="toself", fillcolor="rgba(76,120,168,0.18)",
                             line=dict(width=0), hoverinfo="skip", name="kleinste bis größte"))
    fig.add_trace(go.Scatter(x=xs, y=[r["median"] for r in rows], mode="lines+markers", line=dict(color=C.COLOR_LINE, width=2, dash="dash"), name="Median",
                             hovertemplate="n = %{x}: Median %{y}<extra></extra>"))
    fig.add_trace(go.Scatter(x=xs, y=[r["mean"] for r in rows], mode="lines+markers", line=dict(color=C.COLOR_CORNER, width=3), name="Mittel",
                             hovertemplate="n = %{x}: Mittel %{y:.1f}<extra></extra>"))
    if marker is not None:
        fig.add_trace(go.Scatter(x=[marker[0]], y=[marker[1]], mode="markers", marker=dict(size=14, symbol="diamond", color=C.COLOR_UNSUPPORTED), name="Ihre Instanz",
                                 hovertemplate="n = %{x}: %{y} Punkte<extra></extra>"))
    fig.update_xaxes(title_text="Gegenstände n")
    fig.update_yaxes(title_text="Punkte der Front (log. Achse)", type="log")
    return _base(fig)


def build_share_band(rows):
    """Anteil nicht unterstützter Punkte (Mittel je Instanz) und Anteil der Instanzen ganz ohne nicht unterstützten Punkt, über n."""
    xs = [r["n"] for r in rows]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs, y=[r["share_mean"] for r in rows], mode="lines+markers", line=dict(color=C.COLOR_UNSUPPORTED, width=3), name="Anteil nicht unterstützter Punkte (Mittel je Instanz)",
                             hovertemplate="n = %{x}: %{y:.2f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=xs, y=[r["without_unsupported"] for r in rows], mode="lines+markers", line=dict(color=C.COLOR_CORNER, width=2, dash="dash"),
                             name="Instanzen ohne nicht unterstützten Punkt (Anteil)", hovertemplate="n = %{x}: %{y:.2f}<extra></extra>"))
    fig.update_xaxes(title_text="Gegenstände n")
    fig.update_yaxes(title_text="Anteil (0 bis 1)", range=[-0.03, 1.03])
    return _base(fig, 320)


def build_construction_sizes(ns, plain_sizes, compare_ns, compare_means):
    """Frontgröße der konstruierten Familie C(n, n/2) gegen die typische Familie (gegenläufig, R = 100), log-Achse."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ns, y=plain_sizes, mode="lines+markers", line=dict(color=C.COLOR_UNSUPPORTED, width=3), name="konstruierte Familie",
                             hovertemplate="n = %{x}: %{y:,} Punkte<extra></extra>"))
    fig.add_trace(go.Scatter(x=compare_ns, y=compare_means, mode="lines+markers", line=dict(color=C.COLOR_LINE, width=3), name="gegenläufig, R = 100 (Mittel, 100 Instanzen)",
                             hovertemplate="n = %{x}: %{y:.1f} Punkte<extra></extra>"))
    fig.update_xaxes(title_text="Gegenstände n")
    fig.update_yaxes(title_text="Punkte der Front (log. Achse)", type="log")
    return _base(fig, 320)


def build_construction_shares(ns, plain_shares, disturbed_means, compare_ns, compare_shares):
    """Nicht unterstützter Anteil: konstruiert (ungestört 0), gestört, und die typische Familie."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ns, y=plain_shares, mode="lines+markers", line=dict(color=C.COLOR_CORNER, width=3), name="konstruiert, ungestört",
                             hovertemplate="n = %{x}: %{y:.3f}<extra></extra>"))
    dist_x = [n for n, v in zip(ns, disturbed_means) if v is not None]
    fig.add_trace(go.Scatter(x=dist_x, y=[v for v in disturbed_means if v is not None], mode="lines+markers", line=dict(color=C.COLOR_UNSUPPORTED, width=3), name="konstruiert, gestört (D = 3)",
                             hovertemplate="n = %{x}: %{y:.3f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=compare_ns, y=compare_shares, mode="lines+markers", line=dict(color=C.COLOR_LINE, width=3), name="gegenläufig, R = 100 (Mittel je Instanz)",
                             hovertemplate="n = %{x}: %{y:.2f}<extra></extra>"))
    fig.update_xaxes(title_text="Gegenstände n")
    fig.update_yaxes(title_text="Anteil nicht unterstützter Punkte", range=[-0.03, 1.03])
    return _base(fig, 320)


def build_ties(counts):
    """Lösungen (zulässige Teilmengen) je Frontvektor, in der Reihenfolge der Front (p1 aufsteigend)."""
    counts = np.asarray(counts)
    colors = [C.COLOR_EDGE if c >= 2 else C.COLOR_OTHER for c in counts]
    fig = go.Figure(go.Bar(x=list(range(1, len(counts) + 1)), y=counts.tolist(), marker_color=colors, hovertemplate="Frontvektor %{x}: %{y} Lösungen<extra></extra>"))
    fig.update_xaxes(title_text="Frontvektor Nr. (p1 aufsteigend)")
    fig.update_yaxes(title_text="Lösungen (Teilmengen) je Vektor")
    return _base(fig, 300)

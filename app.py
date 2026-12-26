"""Pareto-Rucksack – die ganze Front und was die Gewichtssumme verpasst - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Biobjektiver 0/1-Rucksack (erfundene Daten): die Pareto-DP (nach Nemhauser und Ullmann, hier mit zwei Zielen) liefert die ganze Front, die Demo misst ihre Größe und den Anteil der Punkte,
den keine Gewichtung der Ziele findet. Aufbau nach DEMO-PLAYBOOK §2; Zahlen aus der Rechnung oder aus `prd_frozen.json` (`tools/prd_make_tables.py`).

Lauffähig mit: streamlit run app.py
"""
# ruff: noqa: E402  (die Hilfsimporte stehen absichtlich hinter dem ersten Aufruf von modul_frisch)

import streamlit as st

import modul_frisch

modul_frisch.aktualisieren(__file__)      # vor den Hilfsimporten: nach einem Update neu laden, bevor einzelne Namen importiert werden

import prd_algorithm as A
import prd_constants as C
import prd_evaluation as ev
import prd_texts as T
from prd_layout import dunkles_design, kopf_css
from prd_presets import (
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)
from prd_scenario import effective_n, worst_case_instance
from prd_visualization import (
    build_construction_shares,
    build_construction_sizes,
    build_front_plot,
    build_lists_chart,
    build_share_band,
    build_size_band,
    build_ties,
)

modul_frisch.aktualisieren(__file__)      # zweiter Aufruf: Stand der eben erst geladenen Hilfsmodule merken

st.set_page_config(page_title="Pareto-Rucksack – Sebastian Hanisch", layout="wide")

CLASS_TEXT = {A.CLASS_CORNER: "Ecke", A.CLASS_EDGE: "unterstützt, auf Kante", A.CLASS_UNSUPPORTED: "nicht unterstützt"}


@st.cache_data(show_spinner="Rechne die Front …")
def _analysis(settings):
    return ev.analyse(settings)


@st.cache_data(show_spinner=False)
def _subsets(settings):
    w, p1, p2 = _analysis(settings).inst.arrays()
    _, a, b, _ = A.enumerate_all(w, p1, p2, _analysis(settings).inst.cap)
    return a, b


@st.cache_data(show_spinner=False)
def _lists(settings):
    inst = _analysis(settings).inst
    w, p1, p2 = inst.arrays()
    return A.nu_lists(w, p1, p2, inst.cap)


@st.cache_data(show_spinner=False)
def _enum_ok(settings):
    a = _analysis(settings)
    return ev.check_against_enumeration(a.inst, a.front)


@st.cache_data(show_spinner=False)
def _ties(settings):
    inst = _analysis(settings).inst
    w, p1, p2 = inst.arrays()
    return A.solution_counts(w, p1, p2, inst.cap)


@st.cache_data(show_spinner="Rechne die konstruierte Familie …")
def _construction(n, D):
    inst = worst_case_instance(n, D, 0)
    w, p1, p2 = inst.arrays()
    F = A.front_dp_fast(w, p1, p2, inst.cap)
    return F, A.classify_points(F)


def table(columns):
    st.dataframe(columns, hide_index=True, width="stretch")


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in prd_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🧩 Pareto-Rucksack – die ganze Front und was die Gewichtssumme verpasst")
st.markdown(
    """
Eine Spedition lädt Sendungen mit Ladevolumen in einen Laderaum und bewertet jede Auswahl mit **zwei Zielen**: Erlös und Pünktlichkeitsgewinn. Die **Pareto-Front** enthält alle Auswahlen,
die sich in keinem Ziel verbessern lassen, ohne das andere zu verschlechtern; die **Pareto-DP** (dynamische Programmierung nach Nemhauser und Ullmann) berechnet sie exakt. Die Demo misst,
**wie viele Punkte die Front hat** und **wie viele davon keine Gewichtung der Ziele findet** („nicht unterstützt“), und wie beides von der Instanzfamilie abhängt.

Alle Daten sind erfunden (Anwendungsbeispiel, keine Beratung). Zum Einstieg gibt es den Expander **💬 In einfachen Worten** (ohne Fachwörter). Weiter unten: vier Experimente (🔬), **🚧 Wo die Annahmen enden** und der Expander **📐 Mathematische Formulierung**.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/pareto-rucksack-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Ein Lkw wird mit Sendungen beladen, und jede Beladung bringt Erlös und Pünktlichkeit. Die beiden Ziele laufen gegeneinander, deshalb gibt es keine einzige beste Beladung, sondern viele gute Kompromisse. Die Demo rechnet alle guten Kompromisse aus (die Pareto-Front) und zählt, wie viele davon man findet, wenn man beide Ziele mit einem festen Umrechnungskurs zu einer Punktzahl verrechnet (Gewichtung). Manche Kompromisse liegen wie in einer Mulde zwischen zwei anderen: Kein Kurs wählt sie je aus, obwohl keine andere Beladung in beidem besser ist. Die Experimente zählen, wie viele das sind und wie die Zahl von der Art der Aufgabe abhängt. Alle Daten sind erfunden.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/pareto-rucksack-erklaert.html)
        """
    )
# erklaerseite:einfach:end

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen (ohne die Regler in den Experimenten).")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    st.markdown("**Instanz**")
    special = st.selectbox(
        "Fall", C.SPECIALS, key="special_select",
        help="Zufallsinstanz der gewählten Familie, das Handbeispiel mit vier Sendungen oder die konstruierte Familie, deren Front C(n, n/2) Punkte hat.",
    )
    fam = st.selectbox(
        "Familie der Ziele", C.FAMILIES, key="fam_select",
        help="unkorreliert: Erlös und Pünktlichkeit unabhängig. gegenläufig: negativ korreliert. gleichläufig: positiv korreliert (nur Gegenprobe). "
             "Bei Handbeispiel und konstruierter Familie wählt sie die Zelle der vorgerechneten Messreihen in den Experimenten 1, 2 und 4.",
    )
    R = st.radio("Wertebereich R der Ziele", C.R_CHOICES, key="R_radio", horizontal=True, help="Erlös und Pünktlichkeit je Sendung liegen in 1 bis R (ganzzahlig).")
    n = st.slider(
        "Sendungen n", *bounds("n_slider"), key="n_slider",
        help="Zahl der Gegenstände. Gilt nicht für das Handbeispiel (4 Sendungen); bei der konstruierten Familie höchstens 16.",
    )
    seed = st.number_input(
        "Zufalls-Seed der Instanz", *bounds("seed_input"), key="seed_input", step=1,
        help="Instanznummer. Bei n = 8, 12, 16, 20, 30, 40 oder 50 und gleicher Familie und gleichem R sind die Nummern 0 bis 99 die Instanzen der vorgerechneten Messreihen. Gilt nur für Zufallsinstanzen.",
    )
    st.button("🎲 Neue Instanz würfeln", width="stretch", on_click=randomize_seed)
    n_eff = effective_n(special, int(n))
    if special == C.SPECIAL_CONSTRUCT:
        st.caption(f"Konstruierte Familie: gerechnet wird mit n = {n_eff} (Obergrenze 16; größere n sind in Experiment 3 vorgerechnet); der Zufalls-Seed gilt nicht.")
    elif special == C.SPECIAL_HAND:
        st.caption("Handbeispiel: n, Zufalls-Seed und Neuwürfeln gelten nicht (vier feste Sendungen).")

sync_query_params({"special_select": special, "fam_select": fam, "R_radio": int(R), "n_slider": int(n), "seed_input": int(seed)})

settings = ev.Settings(special=special, fam=fam, R=int(R), n=int(n), seed=int(seed))
a = _analysis(settings)
F, cls = a.front, a.classes
inst = a.inst
fam_cell = f"{fam}, R = {int(R)}"

# --- Hauptansicht ---------------------------------------------------------------------------------------------------------------------------------

with st.expander("So funktioniert die Pareto-DP", expanded=True):
    st.markdown(
        """
1. **Liste führen.** Nach den ersten i Gegenständen steht eine Liste von Zuständen (Gewicht, Erlös, Pünktlichkeit) bereit; am Anfang nur (0, 0, 0).
2. **Gegenstand i + 1 prüfen.** Jeder Zustand wird einmal ohne und einmal mit dem Gegenstand fortgeführt, wenn das Volumen noch in den Laderaum passt.
3. **Streichen.** Ein Zustand fällt weg, wenn ein anderer nicht schwerer ist und in beiden Zielen mindestens so gut (Dominanz über Gewicht, Erlös und Pünktlichkeit).
4. **Front ablesen.** Nach dem letzten Gegenstand bilden die nicht dominierten Zielvektoren der Liste die Front; gleiche Zielvektoren zählen einmal.

**Warum das funktioniert:** Jede Fortsetzung eines gestrichenen Zustands ist auch für den dominierenden Zustand zulässig und nicht besser. Die Front hat drei Sorten von Punkten:
**Ecken** der Hülle (konvexe Hülle der Front, oben rechts), **unterstützte Punkte auf einer Kante** und **nicht unterstützte Punkte** im Inneren der Hülle, die für keine Gewichtung λ·Erlös + (1 − λ)·Pünktlichkeit
das Maximum sind.
"""
    )
    st.caption(
        f"Instanz: {special}" + ("" if special != C.SPECIAL_RANDOM else f", Familie {fam}, R = {int(R)}, Zufalls-Seed {int(seed)}")
        + f". {inst.n} Sendungen, Kapazität {inst.cap} (halbe Summe der Ladevolumen)."
    )
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Punkte der Front", ev.fmt_int(a.size))
    m2.metric("Ecken", ev.fmt_int(a.corners))
    m3.metric("unterstützt, auf Kante", ev.fmt_int(a.edge))
    m4.metric("nicht unterstützt", ev.fmt_int(a.unsupported), help="Anteil an der Front: " + ev.comma(a.share))
    tab_front, tab_lists, tab_data = st.tabs(["Front und Teilmengen", "Listen der DP", "Sendungen und Frontpunkte"])
    with tab_front:
        if inst.n <= C.LISTS_LIMIT:
            subsets = _subsets(settings)
            st.caption(f"Grau: die Zielvektoren aller zulässigen Teilmengen (bis n = {C.LISTS_LIMIT}); farbig: die Front.")
        else:
            subsets = None
            st.caption(f"Nur die Front (die Teilmengen zeigt die Ansicht bis n = {C.LISTS_LIMIT}). Bei mehr als {C.SCATTER_MAX_POINTS} Punkten ist die Zeichnung ausgedünnt, die Zahlen nicht.")
        st.plotly_chart(build_front_plot(F, cls, subsets=subsets), width="stretch", key="main_chart")
        if inst.n <= C.ENUM_LIMIT:
            if _enum_ok(settings):
                st.caption("✅ Kontrolle: Die Aufzählung aller zulässigen Teilmengen liefert dieselbe Front wie die schnelle DP.")
            else:
                st.error("Die Aufzählung aller Teilmengen weicht von der DP ab. Die Zahlen oben sind nicht verlässlich.")
    with tab_lists:
        if inst.n <= C.LISTS_LIMIT:
            lists, cands = _lists(settings)
            lens = [len(x) for x in lists[1:]]
            st.markdown(f"Lehrbuch-DP: Länge der Liste nach jedem Gegenstand (Zähleinheit: Zustände; die Front hat {a.size} Zielvektoren, die Liste nach dem letzten Gegenstand {lens[-1]} Zustände).")
            st.plotly_chart(build_lists_chart(cands, lens), width="stretch", key="lists_chart")
            step = st.slider("Liste nach Gegenstand Nr. (0 = Anfang)", 0, inst.n, inst.n)
            front_set = {(int(x), int(y)) for x, y in F}
            states = lists[step]
            table({"Gewicht": [s[0] for s in states], "Erlös": [s[1] for s in states], "Pünktlichkeit": [s[2] for s in states],
                   "Zielvektor in der Front": ["ja" if (s[1], s[2]) in front_set else "nein" for s in states]})
        else:
            st.info(f"Die Listen der Lehrbuch-DP zeigt die Demo bis n = {C.LISTS_LIMIT}; für größere n rechnet die schnelle DP (sie streicht nur innerhalb gleichen Gewichts, liefert dieselbe Front).")
    with tab_data:
        w_, p1_, p2_ = inst.arrays()
        table({"Sendung": [f"S{i + 1}" for i in range(inst.n)], "Ladevolumen": w_.tolist(), "Erlös": p1_.tolist(), "Pünktlichkeit": p2_.tolist()})
        shown = min(a.size, 200)
        st.markdown(f"Front, die ersten {shown} von {ev.fmt_int(a.size)} Punkten:")
        table({"Nr.": list(range(1, shown + 1)), "Erlös": F[:shown, 0].tolist(), "Pünktlichkeit": F[:shown, 1].tolist(), "Klasse": [CLASS_TEXT[int(c)] for c in cls[:shown]]})

st.markdown("---")

# --- Experiment 1 ---------------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 1: Wie groß wird die Front?")
st.markdown(
    f"Frontgröße über n für die Familie aus der Seitenleiste (**{fam_cell}**): vorgerechnet, 100 Instanzen je n (Zufalls-Seeds 0 bis 99). Die Raute ist Ihre Instanz. "
    "Es gibt **keine Anpassungskurve**: Die Messung zeigt Werte für n von 8 bis 100, kein Gesetz."
)
band = ev.frozen_band(fam, int(R))
st.plotly_chart(build_size_band(band, marker=(inst.n, a.size)), width="stretch", key="size_chart")
table(ev.table_front_size(band))
kind, text = ev.verdict_front_size(fam, int(R), ev.frozen_cell(fam, int(R), 50), ev.frozen_cell(fam, int(R), 100))
getattr(st, kind)(text)

st.markdown("---")

# --- Experiment 2 ---------------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 2: Was findet die Gewichtssumme?")
st.markdown(
    "Die **Gewichtssumme** maximiert λ·Erlös + (1 − λ)·Pünktlichkeit über alle Auswahlen. Ein **Aufruf** ist ein solches Maximum; bei Gleichstand gewinnt der Punkt mit dem größten Erlös. "
    "Die **dichotomische Suche** (Schema nach Aneja und Nair 1979, hier nach der Darstellung bei Przybylski u. a., arXiv 1911.08937) ruft zuerst die beiden Enden auf und dann je Strecke zwischen zwei gefundenen Punkten "
    "mit der Normalen der Strecke. Sie liefert so die **Ecken** der Hülle; ein Punkt im Inneren einer Kante wird bei dieser Regel nie geliefert. Wer mit derselben Regel einzelne Gewichte probiert, sieht unten, welcher Punkt zu welchem λ gehört."
)
lam = st.slider("Gewicht λ auf den Erlös (in Prozent; auf die Pünktlichkeit entfällt der Rest)", 1, 99, 50, key="lam_slider")
j = A.scalar_best_on_front(F, lam, 100 - lam)
iv = A.support_interval(F, j)
order = {}
for k_, (_, _, idx, new) in enumerate(a.calls, start=1):
    if new:
        order[idx] = k_
st.plotly_chart(build_front_plot(F, cls, selected=j, iso=(lam, 100 - lam), call_order=order, height=420), width="stretch", key="hull_chart")
iv_text = "" if iv is None else f"; dieser Punkt ist das Maximum für λ von {ev.comma(float(iv[0]), 3)} bis {ev.comma(float(iv[1]), 3)}"
st.markdown(
    f"Bei λ = {ev.comma(lam / 100)} liefert die Gewichtssumme den Punkt (Erlös {int(F[j][0])}, Pünktlichkeit {int(F[j][1])}), Klasse: **{CLASS_TEXT[int(cls[j])]}**{iv_text}. "
    "Die Zahlen an den Punkten sind die Nummern der Aufrufe, die den Punkt zuerst finden."
)
e1, e2, e3, e4, e5 = st.columns(5)
e1.metric("Punkte der Front", ev.fmt_int(a.size))
e2.metric("Ecken", ev.fmt_int(a.corners))
e3.metric("unterstützt, auf Kante", ev.fmt_int(a.edge))
e4.metric("nicht unterstützt", ev.fmt_int(a.unsupported))
e5.metric("Aufrufe (dichotomisch)", len(a.calls))
big = int(F.max()) + 1
table({
    "Aufruf": list(range(1, len(a.calls) + 1)),
    "Gewichtung Erlös : Pünktlichkeit": [f"{x} : {y}" + ("  (lexikographisch)" if t < 2 else "") for t, (x, y, _, _) in enumerate(a.calls)],
    "gefundener Punkt (Erlös, Pünktlichkeit)": [f"({int(F[i][0])}, {int(F[i][1])})" for (_, _, i, _) in a.calls],
    "neu gefunden": ["ja" if new else "nein" for (_, _, _, new) in a.calls],
})
st.caption(f"Die beiden ersten Aufrufe geben einem Ziel das Gewicht {big} (größer als jeder Zielwert der Front) und dem anderen das Gewicht 1: Das andere Ziel zählt dann nur bei Gleichstand (lexikographisch).")
kind, text = ev.verdict_gewichtssumme(a.size, a.corners, a.edge, len(a.calls))
getattr(st, kind)(text)
band2 = ev.frozen_band(fam, int(R))
st.markdown(f"**Wie oft gibt es überhaupt nicht unterstützte Punkte?** Vorgerechnet für **{fam_cell}**, 100 Instanzen je n (Zufalls-Seeds 0 bis 99):")
st.plotly_chart(build_share_band(band2), width="stretch", key="share_chart")
table(ev.table_share(band2))
kind, text = ev.verdict_instances_without(fam, int(R), band2[0], next(r for r in band2 if r["n"] == 20))
getattr(st, kind)(text)

st.markdown("---")

# --- Experiment 3 ---------------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 3: Falle „große Front heißt viel verpasst“")
st.markdown(
    "Die **konstruierte Familie** hat Gewicht 1, Kapazität n/2 und Erlöse als Zweierpotenzen (Pünktlichkeit = Summe minus Erlös): alle Auswahlen mit n/2 Sendungen liegen auf einer Geraden, "
    "die Front hat C(n, n/2) Punkte, **alle unterstützt**, aber nur zwei Ecken. Stört man die Werte leicht (D = 3), bleibt die Frontgröße gleich, und ab n = 8 liegt der Anteil im Inneren der Hülle im Mittel über 0,9 (bei n = 4 deutlich darunter). "
    "**Die konstruierte Familie zeigt, dass Frontgröße und nicht unterstützter Anteil nicht auseinander folgen**; in den Zufallsfamilien gegenläufig und unkorreliert wachsen beide gemeinsam mit n. "
    "Der Preis der großen Front: Die Werte brauchen Zweierpotenzen, also große Zahlen (bei ganzzahligen Zielen hat die Front höchstens n·R + 1 Punkte; mit R allein ist sie nicht beschränkt)."
)
c1, c2 = st.columns(2)
n_c = c1.select_slider("n der konstruierten Familie (live)", options=list(range(4, C.CONSTRUCT_N_MAX + 1, 2)), value=12, key="n_konstr")
disturbed = c2.radio("Werte", ["ungestört", f"gestört (D = {C.CONSTRUCT_D})"], key="stoerung", horizontal=True, help="Gestört: jede Pünktlichkeit um 0 bis 3 erhöht, Erlöse und Pünktlichkeit mit M = 2·(n/2)·D + 1 skaliert; Zufalls-Seed 0 der Störung.") != "ungestört"
Fc, clsc = _construction(int(n_c), C.CONSTRUCT_D if disturbed else 0)
Ec = int((clsc == A.CLASS_CORNER).sum())
Kc = int((clsc == A.CLASS_EDGE).sum())
Uc = len(Fc) - Ec - Kc
k1, k2, k3, k4 = st.columns(4)
k1.metric("Punkte der Front", ev.fmt_int(len(Fc)))
k2.metric("Ecken", Ec)
k3.metric("unterstützt, auf Kante", ev.fmt_int(Kc))
k4.metric("nicht unterstützt", ev.fmt_int(Uc), help="Anteil: " + ev.comma(Uc / len(Fc), 3))
st.plotly_chart(build_front_plot(Fc, clsc), width="stretch", key="construct_front")
cn = [4, 6, 8, 10, 12, 14, 16, 18, 20, 22]
cmp_ns = [x for x in C.FROZEN_N if x <= 20]
g1, g2 = st.columns(2)
g1.plotly_chart(build_construction_sizes(cn, [ev.frozen_construct(x, False)["size"] for x in cn], cmp_ns, [ev.frozen_cell("gegenläufig", 100, x)["mean"] for x in cmp_ns]), width="stretch", key="construct_sizes")
cdn = [x for x in cn if x <= 20]
g2.plotly_chart(build_construction_shares(
    cdn, [ev.frozen_construct(x, False)["share_mean"] for x in cdn], [ev.frozen_construct(x, True)["share_mean"] for x in cdn],
    cmp_ns, [ev.frozen_cell("gegenläufig", 100, x)["share_mean"] for x in cmp_ns]), width="stretch", key="construct_shares")
table(ev.table_construction(cn))
kind, text = ev.verdict_construction(int(n_c), ev.frozen_construct(int(n_c), False), ev.frozen_construct(int(n_c), True), ev.frozen_cell("gegenläufig", 100, 16))
getattr(st, kind)(text)

st.markdown("---")

# --- Experiment 4 ---------------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 4: Gleichstände – Punkte oder Lösungen?")
st.markdown(
    "Zwei verschiedene Auswahlen können denselben Zielvektor haben. Die Front zählt **Zielvektoren** (Punkte), nicht Auswahlen (Lösungen): Eine Zählung der Lösungen ergibt mehr Punkte, "
    f"als die Front hat, sobald Gleichstände vorkommen. Live gezählt wird durch Aufzählung aller Teilmengen bis n = {C.TIES_LIVE_LIMIT}; n = 16 und 20 mit 100 Instanzen sind vorgerechnet."
)
if inst.n <= C.TIES_LIVE_LIMIT:
    Ft, cnt = _ties(settings)
    t1, t2, t3 = st.columns(3)
    t1.metric("Frontvektoren (Punkte)", ev.fmt_int(len(Ft)))
    t2.metric("Lösungen (Teilmengen) auf der Front", ev.fmt_int(int(cnt.sum())))
    t3.metric("Vektoren mit mehr als einer Lösung", ev.fmt_int(int((cnt >= 2).sum())))
    st.plotly_chart(build_ties(cnt), width="stretch", key="ties_chart")
    kind, text = ev.verdict_ties(len(Ft), int(cnt.sum()), int((cnt >= 2).sum()))
    getattr(st, kind)(text)
else:
    st.info(f"Die Aufzählung läuft live nur bis n = {C.TIES_LIVE_LIMIT} (2^n Teilmengen); die vorgerechnete Tabelle unten zeigt n = 16 und 20.")
st.markdown("**Vorgerechnet** (100 Instanzen je Zelle, Zufalls-Seeds 3000 bis 3099, Aufzählung):")
table(ev.table_ties())
kind, text = ev.verdict_ties_band(fam, int(R), ev.frozen_ties(fam, int(R), 16), ev.frozen_ties(fam, int(R), 20))
getattr(st, kind)(text)

st.markdown("---")

# --- Grenzen --------------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(T.limits_markdown())
st.markdown(
    "**Bekannte Probleme und Unsicherheiten.** Alle Daten sind erfunden und nur in diesen Familien gemessen. Die Zahlen der vorgerechneten Messreihen sind exakt (ganze Zahlen aus der DP), "
    "gelten aber nur für diese Instanzen (Zufalls-Seeds 0 bis 99, Kontrolle 1000 bis 1099, Gleichstände 3000 bis 3099). Laufzeiten der Cloud sind nicht gemessen."
)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/pareto-rucksack-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind $n$ Sendungen mit Ladevolumen, Erlös und Pünktlichkeitsgewinn und ein Laderaum. Gesucht ist die Menge aller nicht dominierten Zielvektoren (die Front) und die Antwort, welche davon eine Gewichtung der beiden Ziele überhaupt finden kann.

| Symbol | Bedeutung |
|---|---|
| $n$ | Zahl der Sendungen (Gegenstände) |
| $w_i$ | Ladevolumen der Sendung $i$, ganzzahlig in 1 bis 20 |
| $p^1_i,\ p^2_i$ | Erlös und Pünktlichkeitsgewinn der Sendung $i$, ganzzahlig in 1 bis $R$ |
| $C$ | Kapazität des Laderaums, die halbe Summe der Ladevolumen (abgerundet) |
| $x$ | Auswahl, $x_i = 1$ heißt: Sendung $i$ wird geladen |
| $y = (y_1, y_2)$ | Zielvektor einer Auswahl |
| $F$ | Front: die verschiedenen nicht dominierten Zielvektoren |
| $\lambda$ | Gewicht auf das erste Ziel, zwischen 0 und 1 |
| $L_i$ | Liste der Zustände (Gewicht, Erlös, Pünktlichkeit) nach Sendung $i$ |
| $E$ | Zahl der Ecken der Hülle |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/pareto-rucksack-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    for block in T.math_blocks():
        st.markdown(block)

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)

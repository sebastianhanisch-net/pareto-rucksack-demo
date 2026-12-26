"""Feste Texte der App (Grenzen, Formeln). Zahlen stehen nie von Hand da: sie kommen aus den eingefrorenen Messreihen (prd_evaluation) und sind in tests/test_claims.py nachgerechnet."""

import prd_constants as C
import prd_evaluation as ev


def limits_markdown() -> str:
    """Tabelle „Wo die Annahmen enden“ als Markdown."""
    pos50 = ev.frozen_cell("gleichläufig", 100, 50)
    pos100 = ev.frozen_cell("gleichläufig", 100, 100)
    return f"""
| Annahme | Was passiert, wenn sie nicht gilt, und was nicht gemessen ist |
|---|---|
| **Gewichte U{{1..20}} unabhängig von den Zielen, Kapazität die halbe Summe der Ladevolumen** | Nicht gemessen: Gewichte, die mit Erlös oder Pünktlichkeit zusammenhängen (stark korrelierte Instanzen), andere Kapazitätsquoten, n über 100, R = 1000. Alle Zahlen gelten nur für diese Familien. |
| **Ganzzahlige Ziele mit Werten bis R (10 oder 100)** | Bei ganzzahligen Zielen hat die Front höchstens (größter minus kleinster Zielwert der Front) + 1 Punkte, also höchstens n·R + 1; mit R allein ist sie nicht beschränkt; eine exponentiell große Front braucht exponentiell große Zahlen (konstruierte Familie, Experiment 3). Gemessen sind Fronten bis n = 100, daraus folgt kein Wachstumsgesetz. |
| **Gleichstandsregel „größtes p1“ der Gewichtssumme** | Mit dieser Regel liefert die dichotomische Suche nur Ecken, nie einen Kantenpunkt. Wer Gleichstände zugunsten der Gewichtssumme zählt (Kantenpunkte gelten als gefunden), kommt auf eine andere Zahl gefundener Punkte; beide Zählungen sind richtig, sie zählen verschieden. |
| **Gleichläufige Ziele sind die Gegenprobe** | Dort ist die Front klein ({ev.comma(pos50['mean'], 1)} Punkte bei n = 50, {ev.comma(pos100['mean'], 1)} bei n = 100, je Instanz im Mittel), aber nicht frei von nicht unterstützten Punkten: bei n = 100 und R = 100 sind es je Instanz im Mittel {ev.comma(pos100['share_mean'])} der Punkte (gepoolt, also Summe nicht unterstützter durch Summe aller Punkte, {ev.comma(pos100['share_pooled'])}; 100 Instanzen). |
| **Stetig gegen ganzzahlig** | Dass die Gewichtssumme im Stetigen mit echt positiven Gewichten die ganze Front findet, gilt für lineare Probleme (Isermann 1974, zitiert nach Könen und Stiglmayr 2025, Satz 1.8). Im Handbeispiel ist der Punkt (7, 14) im Stetigen von (7; 14,2) dominiert. Schon bei konvexen nichtlinearen Problemen kann die Gewichtssumme mit echt positiven Gewichten Punkte der Front verfehlen, sogar Endpunkte (Könen und Stiglmayr, Beispiel 2.10). |
| **„Typisch polynomial“** | Aussagen der geglätteten Analyse (Überblick: Röglin 2020, arXiv 2010.11064) sind obere Schranken im Erwartungswert für zufällig gestörte Zahlen, kein Messbefund und kein Satz über diese Instanzfamilien. |
| **Namen „Ecke“ und „unterstützt auf Kante“** | Bei Przybylski, Klamroth und Lacour (arXiv 1911.08937) heißt die Ecke „extremal supported“ (deutsch „extrem unterstützt“), der Punkt im Inneren einer Kante „non-extremal supported“. |
| **Rechenzeit** | Die Demo testet keine Laufzeit. Die Cloud ist nicht gemessen; Vergleiche mit anderen Verfahren, etwa einer Evolution, stellt dieses Stück nicht an. |
"""


def math_blocks() -> list[str]:
    """Der Inhalt des Expanders „Mathematische Formulierung“: Lesehilfe, Modell, Verfahren; je Display-Gleichung ein eigener $$-Block."""
    return [
        r"""
**Modell.** Beide Ziele werden maximiert, das Ladevolumen ist durch $C$ begrenzt (vollständig: $x \in \{0,1\}^n$, alle Daten ganzzahlig):
""",
        r"""
$$\max_{x \in \{0,1\}^n} \Big( \textstyle\sum_i p^1_i x_i,\ \sum_i p^2_i x_i \Big) \quad \text{unter} \quad \sum_i w_i x_i \le C, \qquad C = \Big\lfloor \tfrac12 \sum_i w_i \Big\rfloor$$
""",
        r"""
**Dominanz und Front.** Der Zielvektor $y$ dominiert $y'$, wenn er in keinem Ziel schlechter und von $y'$ verschieden ist; $Y$ sei die Menge der Zielvektoren aller zulässigen Auswahlen:
""",
        r"""
$$y \succ y' \iff y_1 \ge y_1' \ \text{und}\ y_2 \ge y_2' \ \text{und}\ y \ne y', \qquad F = \{\, y \in Y : \text{es gibt kein } y' \in Y \text{ mit } y' \succ y \,\}$$
""",
        r"""
**Unterstützt** heißt: Es gibt ein $\lambda \in (0,1)$, für das der Punkt die Gewichtssumme über die Front maximiert (Gleichstand erlaubt). Bei zwei ganzzahligen Zielen fallen „unterstützt“ und „schwach unterstützt“ zusammen (Könen und Stiglmayr 2025, Lemma 2.8):
""",
        r"""
$$y \in F \ \text{unterstützt} \iff \exists\, \lambda \in (0,1):\ \ \lambda y_1 + (1-\lambda) y_2 \ \ge\ \lambda y_1' + (1-\lambda) y_2' \quad \text{für alle } y' \in F$$
""",
        r"""
**Pareto-DP (nach Nemhauser und Ullmann).** Bei Nemhauser und Ullmann hat jeder Gegenstand ein Gewicht und einen Erlös; für weitere Kriterien bleibt der Pseudocode gleich (Röglin 2020, arXiv 2010.11064), die Demo führt zwei Ziele neben dem Gewicht. Die Liste $L_i$ enthält Zustände (Gewicht $g$, Erlös $a$, Pünktlichkeit $b$); $\mathrm{ND}$ streicht jeden Zustand, den ein anderer dominiert (nicht schwerer, in beiden Zielen mindestens so gut, verschieden):
""",
        r"""
$$L_0 = \{(0,0,0)\}, \qquad L_i = \mathrm{ND}\Big( L_{i-1} \cup \big\{ (g + w_i,\ a + p^1_i,\ b + p^2_i) : (g,a,b) \in L_{i-1},\ g + w_i \le C \big\} \Big)$$
""",
        r"""
Die Front besteht aus den nicht dominierten Zielvektoren $(a, b)$ der Zustände in $L_n$. Die schnelle Fassung der Demo streicht nur innerhalb gleichen Gewichts und liefert dieselbe Front (Test gegen die Aufzählung).

**Größenschranke.** Bei ganzzahligen Zielen haben die Punkte der Front paarweise verschiedene Erlöse und paarweise verschiedene Pünktlichkeitswerte (eigene Überlegung):
""",
        r"""
$$|F| \ \le\ \min\big\{ \max_{y \in F} y_1 - \min_{y \in F} y_1,\ \max_{y \in F} y_2 - \min_{y \in F} y_2 \big\} + 1$$
""",
        r"""
**Dichotomische Gewichtssumme.** Ein Aufruf mit den Gewichten $(a, b)$ liefert den Punkt mit dem größten Wert $a y_1 + b y_2$, bei Gleichstand den mit dem größten $y_1$. Nach den zwei Endaufrufen
wird für jede Strecke zwischen zwei gefundenen Punkten $P$ (links) und $Q$ (rechts) mit der Normalen der Strecke aufgerufen:
""",
        r"""
$$a = P_2 - Q_2, \qquad b = Q_1 - P_1$$
""",
        r"""
Liefert der Aufruf einen Punkt mit größerem Wert als $P$ und $Q$, wird er neuer Eckpunkt und die beiden Teilstrecken werden weiter geteilt. Mit $E \ge 2$ Ecken sind das $2E - 1$ Aufrufe (eigene Herleitung, in den Instanzen der Messreihen geprüft). Das Schema stammt von Aneja und Nair (1979) und Cohon (1978); beschrieben ist es hier nach Przybylski u. a. (arXiv 1911.08937).

**Konstruierte Familie.** Mit Gewicht 1, Kapazität $n/2$ ($n$ gerade) und zwei Zweierpotenzen je Sendung liegen alle Auswahlen mit $n/2$ Sendungen auf der Geraden $y_1 + y_2 = \tfrac n2 \, 2^n$:
""",
        r"""
$$w_i = 1, \qquad p^1_i = 2^{\,i-1}, \qquad p^2_i = 2^n - 2^{\,i-1}, \qquad C = \tfrac n2 \quad \Longrightarrow \quad |F| = \binom{n}{n/2}$$
""",
        f"""
Die gestörte Fassung skaliert beide Ziele mit $M = 2 \\cdot \\tfrac n2 \\cdot D + 1$ und addiert zu $p^2_i$ eine Zahl $d_i \\in \\{{0, \\dots, D\\}}$ (hier $D = {C.CONSTRUCT_D}$).

**Literatur.** Röglin (2020), „Smoothed Analysis of Pareto Curves in Multiobjective Optimization“, arXiv 2010.11064 (Nemhauser-Ullmann-Verfahren, geglättete Analyse); Przybylski, Klamroth und Lacour, arXiv 1911.08937
(dichotomisches Schema, Punktklassen); Könen und Stiglmayr (2025), arXiv 2501.13842 (unterstützt und schwach unterstützt). Nemhauser und Ullmann (1969), Aneja und Nair (1979): Originale nicht gelesen.
""",
    ]

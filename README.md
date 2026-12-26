# Pareto-Rucksack – die ganze Front und was die Gewichtssumme verpasst – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-pareto-rucksack-demo.streamlit.app/)**

Stück der Linie **mehrziel** in der „Konzepte“-Reihe der Website „Sebastian Hanisch – Operations Research und Machine Learning“. Das Repo gehört zu `github.com/sebastianhanisch-net/pareto-rucksack-demo`.
Aufgabe: ein **biobjektiver 0/1-Rucksack** (Sendungen mit Ladevolumen in einen Laderaum, Ziele Erlös und Pünktlichkeitsgewinn, beide maximiert, alle Daten erfunden, Anwendungsbeispiel, keine Beratung).
Die **Pareto-DP** (nach Nemhauser und Ullmann, hier mit zwei Zielen) liefert die ganze Front exakt; die Demo misst, **wie viele Punkte die Front hat** und **wie viele davon keine Gewichtung der beiden Ziele findet** („nicht unterstützt“).
Verwandte, bereits veröffentlichte Demos: `zwei-kriterien-demo` (Zuordnung, zwei Kriterien), [`multicriteria-demo`](https://github.com/sebastian-hanisch/multicriteria-demo) (kürzeste Wege mit zwei Zielen),
[`fptas-rucksack-demo`](https://github.com/sebastian-hanisch/fptas-rucksack-demo) (einkriterieller Rucksack), [`pareto-dominanz-demo`](https://github.com/sebastian-hanisch/pareto-dominanz-demo) (Front einer gegebenen Menge),
[`dominanz-labels-demo`](https://github.com/sebastian-hanisch/dominanz-labels-demo) („Dominanz“ als Streichregel für Teilwege).

## Kernfrage

Bei zwei Zielen sieht die **Gewichtssumme** (λ·Erlös + (1 − λ)·Pünktlichkeit maximieren) wie ein vollständiges Verfahren aus. Im Ganzzahligen ist sie es nicht: Punkte der Front im Inneren der konvexen Hülle sind für **keine** Gewichtung das Maximum.
Die Demo zeigt an einem Handbeispiel mit vier Sendungen und dann an Zufallsfamilien, wie groß die Front wird und welcher Anteil nicht unterstützt ist, und in einer konstruierten Familie, dass **Frontgröße und nicht unterstützter Anteil nicht auseinander folgen**.

## Befunde und Korrekturen gegenüber dem Plan

Der Bau folgt `PLAN-01-front.md` (Fassung 2). Abweichungen und Ergänzungen:

* **Gleiche Zahlen wie in der Vormessung.** Die Zellen, die der Plan nennt, ergeben mit dem Generator der Demo dieselben Zahlen (Tabelle unten, `tests/test_claims.py`). Der Plan nennt 10 080 Instanzen für „Aufrufe = 2E − 1“; die Demo zählt in ihren eingefrorenen Messreihen **9 600** (5 400 im Hauptblock, 4 200 im Kontrollblock mit n ≤ 50) und findet keine Ausnahme. Woher die Zahl im Plan stammt, ist hier nicht nachvollzogen.
* **Band über n eingefroren statt live bis n = 30.** Der Plan sah ein Live-Band über 30 Instanzen bis n = 30 vor. Die Demo zeigt für alle n von 8 bis 100 dasselbe eingefrorene Band über **100 Instanzen** je Zelle (`prd_frozen.json`); die Instanz des Reglers erscheint als Raute (bei n = 8, 12, 16, 20, 30, 40 oder 50 und gleicher Familie und gleichem R sind die Zufalls-Seeds 0 bis 99 die Instanzen der Messreihe; bei anderem n ist die Raute keine Instanz der Reihe). Grund: ein einheitlicher Stichprobenumfang, kein Spinner bei n = 30.
* **Keine Rechenzeit in der Oberfläche.** Der Plan wollte die Zeit je Instanz oben anzeigen. Die Demo zeigt keine Zeit; Zeiten hängen vom Rechner ab und sind in keinem Test (siehe „Ehrliche Grenzen“).
* **Konstruierte Familie:** live bis n = 16 (Regler und Obergrenze), eingefroren ungestört bis n = 22 und gestört bis n = 20 (mit der DP gerechnet; der Erzeuger prüft für jede Zeile, dass die Frontgröße C(n, n/2) ist).
* **Presets in der Seitenleiste** (Gerüst und Nutzerentscheidung vom 2026-10-18), nicht in der Hauptfläche.
* **Kein PDF-Export** (siehe „Bewusst nicht umgesetzt“).

## Modell

Gegeben sind n Sendungen mit ganzzahligem Ladevolumen w in 1 bis 20, Erlös p1 und Pünktlichkeitsgewinn p2 in 1 bis R (R = 10 oder 100) und die Kapazität C = ⌊Σw / 2⌋. Beide Ziele werden maximiert.
Die **Front** besteht aus den *verschiedenen* nicht dominierten Zielvektoren (gleiche Vektoren zählen einmal). Jeder Frontpunkt gehört zu einer von drei Klassen:

| Klasse | Bedeutung |
|---|---|
| Ecke | extrem unterstützt: Ecke der konvexen Hülle der Front |
| unterstützt, auf Kante | unterstützt (es gibt ein λ in (0, 1), für das der Punkt maximal ist, Gleichstand erlaubt), aber keine Ecke |
| nicht unterstützt | für kein λ maximal, liegt im Inneren der Hülle |

Instanzfamilien: *unkorreliert* (Erlös und Pünktlichkeit unabhängig), *gegenläufig* (p2 = R + 1 − p1 plus Rauschen) und *gleichläufig* (p2 = p1 plus Rauschen), Rauschen gleichverteilt in −k bis k mit k = ⌈R/10⌉ (auf 1 bis R beschnitten).
Dazu das **Handbeispiel H1** (vier Sendungen, Volumen 1, zwei passen) und die **konstruierte Familie** (Gewicht 1, Erlöse als Zweierpotenzen, Front C(n, n/2) Punkte, alle unterstützt, nur zwei Ecken; gestört mit D = 3).
Die Formeln stehen im Expander „📐 Mathematische Formulierung“ der App. Zufallsquelle: SplitMix64 (`prd_rng.py`, Kopie der Vorlage, Kopier-Test), Zufalls-Seed = Instanznummer.

## Methodik

* **Pareto-DP in zwei Fassungen:** die schnelle (Dominanz innerhalb gleichen Gewichts, numpy) für alle n, die Lehrbuch-Fassung (Dominanz über Gewicht, Erlös und Pünktlichkeit) für die Listenansicht bis n = 12. Beide liefern dieselbe Front; Wahrheit ist die Aufzählung aller Teilmengen (n ≤ 20).
* **Klassifikation** mit ganzzahligen Kreuzprodukten (kein Gleitkomma); der Gewichtsbereich eines Punktes in Brüchen.
* **Dichotomische Gewichtssumme** (Schema nach Aneja und Nair 1979, hier nach der Darstellung bei Przybylski, Klamroth und Lacour, arXiv 1911.08937) mit der Gleichstandsregel „größtes p1“: sie findet nur Ecken, nie einen Kantenpunkt. Aufrufe: 2E − 1 bei E ≥ 2 Ecken, 2 bei E = 1 (eigene Herleitung, in jeder eingefrorenen Instanz geprüft).
* **ε-Constraint** (`scipy.optimize.milp`, HiGHS, `mip_rel_gap = 0`) nur als Orakel in den Tests; jeder Wert wird gegen die Aufzählung geprüft, „Status 0“ gilt nicht als Beweis.
* **Eingefrorene Messreihen** (`prd_frozen.json`, Erzeuger `tools/prd_make_tables.py`, Vergleich mit `--check`): Zufallsfamilien 100 Instanzen je Zelle (Zufalls-Seeds 0 bis 99), Kontrollblock 1 000 bis 1 099 (n ≤ 50), Gleichstände 3 000 bis 3 099 (n = 16 und 20), konstruierte Familie.
* **Zähleinheiten** werden nie gemischt: Frontpunkte (Vektoren), Aufrufe der Gewichtssumme, Länge von DP-Listen (Zustände), Teilmengen (Lösungen), Instanzen. „Mittel je Instanz“ und „gepoolt“ (Summe durch Summe) sind verschiedene Zahlen und stehen getrennt.

## Befunde (gemessen, keine Behauptungen)

Alle Zahlen: 100 Instanzen je Zelle (Zufalls-Seeds 0 bis 99), Mittel über die Instanzen, außer wo „gepoolt“ steht. Jede Zahl ist in `tests/test_claims.py` aus `prd_frozen.json` nachgerechnet (die Datei in `tests/test_frozen.py` gegen Neu-Rechnen).

| Frage | Befund | Test |
|---|---|---|
| Wie groß wird die Front (gegenläufig, R = 100)? | n = 50: **143,5** Punkte im Mittel (Median 141, größte 235); n = 100: **392,1** (Median 389, größte 524), Faktor 2,7 | `test_front_sizes` |
| … unkorreliert, R = 100 | n = 50: **44,4**; n = 100: **136,3** | `test_front_sizes` |
| … gleichläufig, R = 100 (Gegenprobe) | n = 50: **2,5**; n = 100: **4,8** (größte 14) | `test_front_sizes` |
| Welcher Anteil der Frontpunkte ist nicht unterstützt (Mittel je Instanz)? | gegenläufig R = 100: **0,90** (n = 50), **0,93** (n = 100); unkorreliert R = 100: **0,74**, **0,85**; gleichläufig R = 100: **0,07**, **0,22** | `test_unsupported_shares` |
| … gepoolt (Summe durch Summe) | gleichläufig R = 100, n = 100: **0,30** (Mittel je Instanz 0,22); gegenläufig R = 100, n = 100: 0,93 (beide gleich) | `test_unsupported_shares` |
| Wie oft hat eine Instanz überhaupt keinen nicht unterstützten Punkt? | unkorreliert R = 100: **0,61** der Instanzen bei n = 8, **0,06** bei n = 20; gegenläufig R = 100: **0,13** und **0,00**; gleichläufig R = 100: **0,97** bei n = 20, **0,40** bei n = 100 | `test_instances_without_unsupported` |
| Kommen Kantenpunkte (unterstützt, keine Ecke) vor? | gegenläufig R = 10, n = 50: in **79** von 100 Instanzen mindestens einer; gegenläufig R = 100, n = 50: in **11** von 100 | `test_edge_points` |
| Stimmt „Aufrufe der dichotomischen Suche = 2E − 1“ (E = 1: 2)? | **9 600** von 9 600 eingefrorenen Instanzen (5 400 und 4 200), keine Ausnahme | `test_dichotomic_call_formula` |
| Handbeispiel H1 | 5 Frontpunkte, 3 Ecken, **2** nicht unterstützt ((7, 14) und (14, 7)), 5 Aufrufe; im Stetigen wird (7, 14) von (7; 14,2) dominiert | `test_handbeispiel`, `tests/test_algorithm.py` |
| Konstruierte Familie, ungestört | n = 16: **12 870** Punkte, 2 Ecken, **0** nicht unterstützt; n = 22: **705 432** Punkte | `test_construction` |
| … gestört (D = 3, 5 Störungen) | Anteil nicht unterstützt **0,917** bei n = 8, **0,998** bei n = 16 (je 5 Störungen; bei n = 8 ist schon die zweite Stelle nicht stabil: mit 200 statt 5 Störungen liegt der Mittelwert bei 0,902) | `test_construction` |
| … gegenläufig R = 100, n = 16 zum Vergleich | **24,2** Punkte, Anteil nicht unterstützt **0,72** | `test_construction` |
| Gleichstände (Lösungen je Vektor, Zähleinheit Teilmengen gegen Vektoren) | gegenläufig R = 10, n = 20: **0,33** der Frontvektoren mit mehr als einer Lösung, **1,63** Lösungen je Vektor, in **92** von 100 Instanzen mindestens ein Gleichstand | `test_ties` |
| … ohne großen Effekt | gegenläufig R = 100, n = 20: 0,01 und 1,01, in 20 von 100 Instanzen; unkorreliert R = 100: n = 16 in 0 von 100, n = 20 in **4** von 100 Instanzen; gleichläufig R = 100: in 0 von 100 | `test_ties` |
| Kontrollblock (Instanzen 1 000 bis 1 099) | Mittelwerte der Frontgröße liegen innerhalb von fünf Standardfehlern des Hauptblocks (alle Zellen mit n ≤ 50) | `tests/test_frozen.py` |

**Was daraus folgt, und was nicht.** Bei R = 100 und n = 50 bis 100 ist in den Familien gegenläufig (0,90 und 0,93) und unkorreliert (0,74 und 0,85) der Großteil der Front nicht unterstützt; bei n = 8 liegt der Anteil in diesen Familien (R = 10 und 100) unter der Hälfte, und bei R = 10 braucht es größere n; der Anteil wächst aber mit n.
Gleichläufige Ziele sind die Gegenprobe (kleine Front; nicht unterstützte Punkte selten bei R = 10 und bei n ≤ 50, bei n = 100 und R = 100 aber im Mittel 0,22 der Punkte).
In der konstruierten Familie ist die Front sehr groß und **trotzdem** voll unterstützt (nur 2 Ecken); gestört (D = 3) liegt der Anteil bei n = 8 über 0,9 und wächst bis 0,998 (n = 16). Das zeigt, dass beide Größen nicht auseinander folgen, nicht, dass große Fronten selten sind.
„Alle unterstützt“ heißt nicht „alle von der Gewichtssumme geliefert“: Kantenpunkte liefert die Gewichtssumme mit der Regel „größtes p1“ nie.

## Ehrliche Grenzen

* **Nur diese Familien.** Gewichte U{1..20} unabhängig von den Zielen, Kapazität die halbe Summe, R = 10 oder 100, n bis 100. Nicht gemessen: Gewichte, die mit den Zielen zusammenhängen (stark korrelierte Instanzen), andere Kapazitätsquoten, R = 1 000, n über 100. Aus den Zahlen folgt kein Wachstumsgesetz (keine Anpassungskurve).
* **Stichprobe.** 100 Instanzen je Zelle; die Zahlen sind exakt, gelten aber für diese Instanzen. Der Test lässt beim Kontrollblock für die Mittel der Frontgröße höchstens fünf Standardfehler Abweichung zum Hauptblock zu; gemessen liegen die Abweichungen darunter. Die Spalte der Instanzen ohne nicht unterstützten Punkt bei n = 8 ist ein Anteil aus 100 Instanzen; sein Standardfehler beträgt höchstens fünf Prozentpunkte.
* **Gleichstandsregel.** Mit „größtes p1“ liefert die dichotomische Suche nur Ecken. Wer Kantenpunkte als „gefunden“ zählt (optimistische Zählung), kommt auf andere Zahlen gefundener Punkte; beide Zählungen sind richtig, sie zählen verschieden.
* **Stetig gegen ganzzahlig:** Bei linearen Problemen findet die Gewichtssumme im Stetigen mit echt positiven Gewichten die ganze Front (Isermann 1974, zitiert nach Könen und Stiglmayr, arXiv 2501.13842, Satz 1.8); schon bei konvexen nichtlinearen Problemen kann sie mit echt positiven Gewichten Punkte der Front verfehlen, sogar Endpunkte (dort Beispiel 2.10).
* **Literatur.** Die Pareto-DP stammt von Nemhauser und Ullmann (1969), die dichotomische Gewichtssumme von Aneja und Nair (1979); die Originale sind nicht gelesen, beschrieben sind die Verfahren nach Röglin (2020, arXiv 2010.11064) und Przybylski u. a. (arXiv 1911.08937). Die Schranken der geglätteten Analyse (Überblick bei Röglin) gelten im Erwartungswert für zufällig gestörte Zahlen; sie sind hier **nicht** gemessen und kein Befund über diese Familien.
  „Ecke“ entspricht „extrem unterstützt“ (extreme supported, bei Könen und Stiglmayr definiert), „unterstützt, auf Kante“ dem „non-extremal supported“ bei Przybylski u. a.
* **Rechenzeit.** Die Demo testet keine Zeit. Zur Orientierung, einmal auf dem Entwicklungsrechner gemessen, nicht getestet: die schnelle DP braucht für eine gegenläufige Instanz mit R = 100 bei n = 50 rund 0,08 Sekunden, bei n = 100 rund 1,6 Sekunden. Die Cloud ist nicht gemessen.

## Verifikation

* **Kern gegen Handrechnung:** H1 (Front, Listenlängen 2, 4, 7, 10, Klassen, Gewichtsbereiche in Brüchen, fünf Aufrufe), W1 (konstruiert, alle unterstützt, zwei Ecken) und T1 (Gleichstand: drei Lösungen, zwei Vektoren) in `tests/test_algorithm.py`.
* **Orakel** (`tests/test_oracle_pareto_rucksack.py`): Front aus Aufzählung in reinem Python = schnelle DP = Lehrbuch-DP (n ≤ 10) = ε-Constraint mit `milp` (jeder Wert gegen die Aufzählung); „unterstützt“ gegen die Definition (rationales λ) **und** gegen ein LP (`linprog`), nicht gegen die Hülle der Demo; jeder Aufruf der Gewichtssumme gegen das Maximum über alle Teilmengen; Lösungszahlen gegen reines Python; Eigenschaften (streng nicht dominiert, Randpunkte unterstützt, |F| ≤ Spanne + 1, Permutation der Sendungen, Einheit des zweiten Ziels).
  Selbsttests, die einen eingebauten Fehler finden müssen: Dominanz nur nach Erlös, Hülle ohne Kantenpunkte.
* **Kampagne außerhalb der Suite** (nicht im Repo): 288 Zufallsinstanzen (n = 6 bis 16, alle Familien, R = 10 und 100) mit Aufzählung als Wahrheit, 1 477 Frontpunkte gegen die Definition von „unterstützt“, dazu 18 Instanzen mit n = 18 und 20: keine Abweichung.
* **Randfälle:** n = 1, n = 2, ein einziger Frontpunkt, alle Profite gleich, Kapazität 0 und Kapazität gleich der Summe, R = 3 (Rauschen k = 1), konstruierte Familie bei n = 1 bis 3.
* **Verdikte** als reine Funktionen an von Hand gesetzten Werten (`tests/test_verdicts.py`) und je Preset in der App (`tests/test_app.py`).
* **Eingefrorene Messreihen:** Form, innere Widersprüche, Stichprobe gegen Neu-Rechnen (`tools/prd_make_tables.py --check --quick`), eine manipulierte Zeile wird gefunden; vollständiger Abgleich mit `--check`.
* **Oberfläche:** AppTest für Standardlauf, jedes Preset, jede Familie × R × n an den Grenzen, jeden Regler an seinen Grenzen, Permalink; Layout (Schnellstart oben, fester Kopf, aktives Preset hervorgehoben) und Footer.
* **Hilfsmodule:** `modul_frisch.py` mit den Tests der Vorlage, Kopier-Test von `prd_rng.py` (Hash über den Quelltext), `test_runtime_imports.py`.

## Tests

`python -m pytest tests -q` (Test-venv, `requirements-dev.txt`): **157 Tests**, rund 50 Sekunden. Zusammensetzung: Kern und Handbeispiele 19, Orakel 7, Randfälle 8, Instanzen und Zufallsquelle 8, Verdikte 12, Claims (Zahlen der README) 13, eingefrorene Messreihen 18,
Presets 7, App (Standardlauf, Presets, Familien × R × n, Regler, Permalink) 29, Smoke-Test der Vorlage 3, Layout 14, Footer 2, `modul_frisch` 16, Laufzeit-Importe 1.
Kein Test hängt an einer Rechenzeit; Lösungsläufe (`milp`, `linprog`) werden nur als Mengen und Werte gegen die Aufzählung geprüft.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Canary |
| `.gitignore` | venv, Caches, Streamlit-Secrets |
| `.streamlit/config.toml` | Streamlit-Einstellungen (keine Nutzungsstatistik) |
| `app.py` | Streamlit-App: Hauptansicht „So funktioniert die Pareto-DP“, vier Experimente, Grenzen, Formeln |
| `modul_frisch.py` | lädt geänderte Hilfsmodule nach einem Update neu (Kopie aus `taktik-muster-demo`) |
| `prd_algorithm.py` | Kern: Aufzählung, schnelle und Lehrbuch-DP, Hülle, Klassen, Gewichtsbereich, dichotomische Gewichtssumme, Lösungszahlen |
| `prd_constants.py` | Reglergrenzen, Annahmen, Farben, Presets |
| `prd_evaluation.py` | Kennzahlen, eingefrorene Messreihen lesen, Verdikt-Funktionen, Tabellen |
| `prd_frozen.json` | eingefrorene Messreihen (vom Erzeuger geschrieben, nicht von Hand) |
| `prd_layout.py` | fester Kopf (Stylesheet) |
| `prd_presets.py` | Permalink, Presets, Zufalls-Seed-Button |
| `prd_rng.py` | SplitMix64 (unveränderte Kopie der Vorlage) |
| `prd_scenario.py` | Instanzen: Zufallsfamilien, Handbeispiel, konstruierte Familie |
| `prd_texts.py` | feste Texte: Grenzen und Formeln |
| `prd_visualization.py` | Plotly-Abbildungen (Achsen gesperrt, Fronten über 2 000 Punkten ausgedünnt gezeichnet) |
| `requirements-dev.txt` | Laufzeit plus pytest und scipy (nur Orakel-Tests) |
| `requirements.txt` | Laufzeit-Bibliotheken (ungepinnt) |
| `tools/prd_make_tables.py` | Erzeuger und Prüfer von `prd_frozen.json` |
| `tests/` | Handbeispiele, Orakel, Randfälle, Verdikte, Messreihen, Claims, Presets, Layout, AppTest, Footer, Hilfsmodule |

## Bewusst nicht umgesetzt

* **Kein PDF-Export** der Front oder der Tabellen: Die Zahlen stehen in der Oberfläche und in `prd_frozen.json`.
* **Kein Vergleich mit anderen Verfahren** (Evolution, ε-Constraint als Rechenweg in der App) und **keine Laufzeitmessung** in der Oberfläche: Rechenzeiten sind rechnerabhängig und nicht getestet.
* **Keine Kurvenanpassung** an die Frontgröße über n: Die Messung reicht bis n = 100, ein Wachstumsgesetz folgt daraus nicht.
* **Keine stark korrelierten Instanzen, kein R = 1 000, kein n über 100** (siehe „Ehrliche Grenzen“).
* **Keine Näherungsverfahren und keine Fronten mit drei oder mehr Zielen.**

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly und NumPy (SciPy nur in den Tests).

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).

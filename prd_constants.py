"""Konstanten: Regler-Grenzen, feste Annahmen, Farben und Presets.

Rechenbudget (DEMO-PLAYBOOK §1c): Die Seitenleiste erlaubt n bis 60. Am Maximum rechnet die schnelle Pareto-DP (`front_dp_fast`) je Instanz Zehntelsekunden
(eigene Messung im Bericht; die Cloud ist langsamer), die Komplexität ist O(Σ_i |Liste_i| · log |Liste_i|) mit Listenlänge bis zur Frontgröße (bis n = 60 im Mittel
rund 180 Punkte bei gegenläufigen Zielen mit Werten bis 100). Die Lehrbuch-DP (`nu_lists`, quadratisch in der Listenlänge) läuft nur bis n = 12, die Aufzählung
aller 2^n Teilmengen nur bis n = 18 (Gleichstände) und n = 20 (Kontrolle der DP); alles Größere ist vorgerechnet und eingefroren (`prd_frozen.json`)."""

N_MIN, N_MAX, DEFAULT_N = 4, 60, 12
SEED_MAX, DEFAULT_SEED = 999999, 0
WEIGHT_MAX = 20                      # Ladevolumen w ∈ U{1..20}
CAPACITY_SHARE = 0.5                 # Kapazität ⌊Σw / 2⌋
R_CHOICES = (10, 100)                # Wertebereich R der Erlöse und Pünktlichkeitsgewinne; R = 3 nur als Randfall im Test
DEFAULT_R = 100

FAMILIES = ("unkorreliert", "gegenläufig", "gleichläufig")
FAMILY_CODE = {"unkorreliert": 1, "gleichläufig": 2, "gegenläufig": 3}   # Teil des Seeds der Instanz: nie ändern, die eingefrorenen Zahlen hängen daran
DEFAULT_FAMILY = "gegenläufig"

SPECIAL_RANDOM = "Zufallsinstanz"
SPECIAL_HAND = "Handbeispiel H1 (4 Sendungen)"
SPECIAL_CONSTRUCT = "Konstruierte Familie (Zweierpotenzen)"
SPECIALS = (SPECIAL_RANDOM, SPECIAL_HAND, SPECIAL_CONSTRUCT)
DEFAULT_SPECIAL = SPECIAL_HAND

CONSTRUCT_N_MAX = 16                 # Front C(16, 8) = 12 870 Punkte; darüber nur eingefroren
CONSTRUCT_N_FROZEN = (18, 20, 22)    # ungestört vorgerechnet (Front C(n, n/2))
CONSTRUCT_D = 3                      # Störung d_i ∈ 0..3 der gestörten Fassung
CONSTRUCT_RUNS = 5                   # Störungen je n

ENUM_LIMIT = 20                      # Aufzählung aller Teilmengen: höchstens 2^20
TIES_LIVE_LIMIT = 18                 # Gleichstände live bis n = 18, n = 16 und 20 eingefroren
LISTS_LIMIT = 12                     # Lehrbuch-DP (Listen je Gegenstand) und Streudiagramm aller Teilmengen bis n = 12
SCATTER_MAX_POINTS = 2000            # Fronten darüber werden für die Anzeige ausgedünnt (die Zahlen bleiben vollständig)

FROZEN_FILE = "prd_frozen.json"
FROZEN_N = (8, 12, 16, 20, 30, 40, 50, 75, 100)
FROZEN_INSTANCES = 100               # Instanznummern 0 bis 99; Kontrollblock 1000 bis 1099 (nur n ≤ 50)
FROZEN_CHECK_BLOCK = 1000
TIES_INSTANCE_START = 3000           # Gleichstände: Instanznummern 3000 bis 3099, n = 16 und 20
TIES_N = (16, 20)

COLOR_CORNER = "#2F6B65"             # Ecke
COLOR_EDGE = "#e8a33d"               # unterstützt, auf einer Kante
COLOR_UNSUPPORTED = "#c0504d"        # nicht unterstützt
COLOR_OTHER = "rgba(150,150,150,0.45)"
COLOR_LINE = "#4c78a8"
CLASS_NAMES = ("Ecke", "unterstützt, auf Kante", "nicht unterstützt")
CLASS_COLORS = (COLOR_CORNER, COLOR_EDGE, COLOR_UNSUPPORTED)

PRESETS = {
    "Kleinstes Beispiel (H1)": {"special": SPECIAL_HAND, "fam": DEFAULT_FAMILY, "R": DEFAULT_R, "n": DEFAULT_N, "seed": DEFAULT_SEED},
    "Gegenläufig": {"special": SPECIAL_RANDOM, "fam": "gegenläufig", "R": 100, "n": 12, "seed": 0},
    "Gleichläufig (Gegenprobe)": {"special": SPECIAL_RANDOM, "fam": "gleichläufig", "R": 100, "n": 12, "seed": 0},
    "Große Front, alles unterstützt": {"special": SPECIAL_CONSTRUCT, "fam": DEFAULT_FAMILY, "R": DEFAULT_R, "n": 12, "seed": DEFAULT_SEED},
    "Gleichstände": {"special": SPECIAL_RANDOM, "fam": "gegenläufig", "R": 10, "n": 12, "seed": 2},   # Zufalls-Seed 2: unter den ersten Zufalls-Seeds der erste, dessen Front Gleichstände hat (Seed 0 hat keine)
}
PRESET_HELP = {
    "Kleinstes Beispiel (H1)": "Das Handbeispiel mit vier Sendungen: fünf Frontpunkte, drei Ecken, zwei nicht unterstützte Punkte; von Hand nachrechenbar.",
    "Gegenläufig": "Zufallsinstanz mit 12 Sendungen, Erlös und Pünktlichkeit gegenläufig, Werte bis 100: eine Front, in der Punkte für keine Gewichtung erreichbar sind.",
    "Gleichläufig (Gegenprobe)": "Zufallsinstanz mit 12 Sendungen, beide Ziele gleichläufig: die Front ist klein, fast nichts ist nicht unterstützt (der Fall ohne Effekt).",
    "Große Front, alles unterstützt": "Konstruierte Familie mit 12 Sendungen: 924 Frontpunkte, alle unterstützt, nur zwei sind Ecken.",
    "Gleichstände": "Zufallsinstanz mit 12 Sendungen, gegenläufig, Werte nur bis 10: mehrere Teilmengen liefern denselben Zielvektor.",
}

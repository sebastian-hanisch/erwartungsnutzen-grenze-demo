"""Konstanten: Regler-Grenzen, feste Annahmen, Farben und Presets.

Die Beträge der Kapazitätsvariante sind AUSGEDACHT (kein Fall): -100 und 200 GE aus dem ausgedachten Kapazitätsfall (G niedrig / hoch), 190 GE ein ausgedachter Mietvertrag mit Festpreis.
Die K/T-Beträge (0 / 2400 / 2500) und die Wahrscheinlichkeiten 33 / 66 / 1 % sind die, mit denen Kahneman/Tversky 1979 diese Struktur zeigten (Problem 1 und 2, zitiert nach Folien von Sarver)."""

SEED_MAX, DEFAULT_SEED = 999999, 160102

KAPAZITAET = (-100, 190, 200)
KT = (0, 2400, 2500)

E1_FAMILIEN = ("Exponential (ρ)", "Potenz (γ)", "Freier Wert t")
E1_RHO = (10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 100000)
E1_NVEC = (1000, 10000, 100000, 1000000)
E3_S = (0.001, 0.003, 0.01, 0.03, 0.1)
E3_RATIO = (0.1, 0.3, 1.0, 3.0, 10.0, 100.0)
E4_PAARE = ("Problem 1 und 2 (gemeinsame Konsequenz)", "Problem 3 und 4 (gemeinsamer Faktor)")
E5_WAHL = ("Urne (Ellsberg)", "Kapazitätsfall mit Spanne")
E5_W = (1, 10, 100)
E5_K_MAX = 60                       # Raster der Prior-Grenzen: Urne k/90 (0 bis 2/3), Kapazitätsfall k/60 (0 bis 1)
PLOT_DAUER_HINWEIS = "Beträge in Geldeinheiten (GE)"

COLOR_B = "#2F6B65"
COLOR_A = "#C0504D"
COLOR_LINE = "#4c78a8"
COLOR_GREY = "rgba(150,150,150,0.55)"
MUSTER_FARBEN = ("#2F6B65", "#C0504D", "#4c78a8", "#E0A030")   # (B,C), (A,D), (B,D), (A,C)

PRESETS = {
    "Kapazitätsvariante (190 GE)": {},
    "K/T 1979 (2400 / 2500)": {"e1_x0": 0, "e1_x1": 2400, "e1_x2": 2500, "e1_rho": 5000, "e1_t": 0.95},
    "Struktur gebrochen (q = 33 %)": {"e2_q": 33.0, "e2_t": 0.985},
    "Rauschen (je 72 Personen)": {"e3_s": 0.003, "e3_ratio": 10.0, "e3_tmean": 0.98, "e3_tsd": 0.005},
    "Gewichtung (γ = 0,61)": {"e1_x0": 0, "e1_x1": 2400, "e1_x2": 2500, "e1_rho": 5000, "e1_t": 0.95, "e4_gamma": 0.61, "e4_alpha": 0.88},
    "Ellsberg-Urne": {"e5_wahl": E5_WAHL[0], "e5_l": 20, "e5_u": 40, "e5_pb": 20},
    "Kapazitätsfall mit Spanne": {"e5_wahl": E5_WAHL[1], "e5_l": 24, "e5_u": 36, "e5_pb": 30},
}
PRESET_HELP = {
    "Kapazitätsvariante (190 GE)": "Standardeinstellung der App: die Beträge −100 / 190 / 200 GE (ausgedacht, kein Fall) mit der Struktur 33 / 66 / 1 %.",
    "K/T 1979 (2400 / 2500)": "Die Beträge 0 / 2400 / 2500 mit derselben Struktur (Variante des Allais-Beispiels nach Kahneman/Tversky 1979).",
    "Struktur gebrochen (q = 33 %)": "Frage 2 mit q = 33 % statt 34 % als Wahrscheinlichkeit von x1 in D: die gemeinsame Konsequenz stimmt nicht mehr, ein Fenster öffnet sich.",
    "Rauschen (je 72 Personen)": "Ungleiches Antwortrauschen (Frage 2 zehnmal so stark wie Frage 1), je 72 Befragte: die Randsumme steigt über 1, aber nicht über 3/2.",
    "Gewichtung (γ = 0,61)": "K/T-Beträge mit der Gewichtungsfunktion bei γ = 0,61 und α = 0,88 (Werte von Tversky/Kahneman 1992, zitiert nach Brandstätter u. a. 2006): das Muster (B, C) wird erklärt.",
    "Ellsberg-Urne": "Die Urne mit dem Prior-Intervall [20/90, 40/90], das 1/3 im Innern enthält: Maxmin erklärt beide Wahlen.",
    "Kapazitätsfall mit Spanne": "Der ausgedachte Kapazitätsfall mit P(hoch) nur als Intervall [24/60, 36/60]: Maxmin wählt K, obwohl ein Teil der Priors G wählen würde.",
}

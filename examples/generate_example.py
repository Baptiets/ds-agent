"""Génère un jeu de données synthétique de locations de vélos (examples/velos.csv).

Les relations sont volontairement plantées pour que l'agent ait des choses à trouver :
- plus de locations quand il fait doux, moins quand il pleut ;
- pic en semaine aux stations « Gare » et « Campus » (trajets domicile-travail) ;
- quelques valeurs manquantes et une anomalie de capteur (température à -40 °C).

    python examples/generate_example.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n_days = 365
stations = ["Gare", "Campus", "Centre", "Parc", "Port"]

dates = pd.date_range("2025-01-01", periods=n_days, freq="D")
rows = []
for date in dates:
    day_of_year = date.dayofyear
    temp = 12 + 9 * np.sin(2 * np.pi * (day_of_year - 110) / 365) + rng.normal(0, 3)
    weather = rng.choice(["soleil", "nuageux", "pluie"], p=[0.45, 0.35, 0.20])
    weekend = date.dayofweek >= 5
    for station in stations:
        base = {"Gare": 120, "Campus": 90, "Centre": 100, "Parc": 60, "Port": 40}[station]
        if not weekend and station in ("Gare", "Campus"):
            base *= 1.6
        if weekend and station in ("Parc", "Port"):
            base *= 1.8
        effect = 1 + 0.04 * (temp - 12)
        effect *= {"soleil": 1.15, "nuageux": 1.0, "pluie": 0.55}[weather]
        rentals = max(0, int(rng.normal(base * effect, base * 0.12)))
        duration = rng.normal(28 if weekend else 17, 4) + (6 if station in ("Parc", "Port") else 0)
        rows.append(
            {
                "date": date.date().isoformat(),
                "station": station,
                "meteo": weather,
                "temperature_c": round(temp, 1),
                "week_end": int(weekend),
                "nb_locations": rentals,
                "duree_moyenne_min": round(max(duration, 3), 1),
            }
        )

df = pd.DataFrame(rows)
# Valeurs manquantes (capteur météo en panne) et anomalie
missing_idx = rng.choice(df.index, size=40, replace=False)
df.loc[missing_idx, "temperature_c"] = np.nan
df.loc[rng.choice(df.index, size=3, replace=False), "temperature_c"] = -40.0

out = Path(__file__).parent / "velos.csv"
df.to_csv(out, index=False)
print(f"{len(df)} lignes écrites dans {out}")

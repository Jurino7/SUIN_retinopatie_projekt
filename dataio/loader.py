"""Načítání datového souboru (CSV)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

TARGET = "target"

def nacti_data(cesta: str | Path) -> pd.DataFrame:
    cesta = Path(cesta)
    if not cesta.exists():
        raise FileNotFoundError(f"Vstupní soubor neexistuje: {cesta}")

    if cesta.suffix.lower() != ".csv":
        raise ValueError(f"Nepodporovaný formát vstupu: {cesta.suffix} (očekáván .csv)")
    data = pd.read_csv(cesta)
    if TARGET not in data.columns:
        raise ValueError(f"Chybí sloupec '{TARGET}' v souboru {cesta}.")
    return data

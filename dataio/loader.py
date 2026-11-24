"""Načítání datových souborů (CSV i XLSX)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

TARGET = "target"


def nacti_data(cesta: str | Path) -> pd.DataFrame:
    """Načte trénovací data z CSV nebo XLSX a zkontroluje vhodný formát."""
    cesta = Path(cesta)
    if not cesta.exists():
        raise FileNotFoundError(f"Vstupní soubor neexistuje: {cesta}")

    if cesta.suffix.lower() in {".csv"}:
        data = pd.read_csv(cesta)
    elif cesta.suffix.lower() in {".xlsx", ".xls"}:
        data = pd.read_excel(cesta)
    else:
        raise ValueError(f"Nepodporovaný formát vstupu: {cesta.suffix}")

    if TARGET not in data.columns:
        raise ValueError(f"Chybí sloupec '{TARGET}' v souboru {cesta}.")
    return data

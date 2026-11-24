"""Trénování modelu detekce diabetické retinopatie.

Postup:

1. načte trénovací data (``data/ocni_nalez.csv``, volitelně XLSX),
2. paralelně (joblib, n_jobs=-1) provede výběr modelu a hyperparameter
   search přes stratifikovanou křížovou validaci s metrikou MCC,
3. pro nejlepší model spočte out-of-fold pravděpodobnosti a na nich
   naladí klasifikační práh maximalizující MCC,
4. natrénuje finální pipeline na celých trénovacích datech a uloží ji
   (i s naučeným předzpracováním a prahem) do ``models/``.

Spuštění:

    python train.py                 # použije config/config.json
    python train.py --data data/ocni_nalez.csv
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from dataio.loader import nacti_data
from src.model import (hledej_nejlepsi_model, nalad_prah,
                       oof_pravdepodobnosti, mcc_z_predikci)
from utils import matice_zamen, mcc

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config" / "config.json"


def _nastav_utf8_vystup() -> None:
    """Windows souborová konzole (cp1252) neumí všechnu diacritiku."""
    for proud in (sys.stdout, sys.stderr):
        if hasattr(proud, "reconfigure"):
            proud.reconfigure(encoding="utf-8", errors="replace")


def _nacti_konfiguraci() -> dict:
    if CONFIG_PATH.exists():
        return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"Chybí konfigurace: {CONFIG_PATH}")


def natrenuj(cesta_dat: Path, konfig: dict) -> dict:
    """Trénink s výběrem modelu; vrací souhrn pro log a uložení."""
    pocet_folds = int(konfig.get("pocet_folds", 5))
    seed = int(konfig.get("test_seed", 42))
    n_jobs = int(konfig.get("n_jobs", -1))
    max_kombinaci = int(konfig.get("max_kombinaci", 12))
    rozliseni_prahu = int(konfig.get("prah_rozliseni", 181))

    data = nacti_data(cesta_dat)
    x = data.drop(columns=["target"])
    y = data["target"].to_numpy(dtype=int)
    print(f"[train] načteno {len(data)} vzorků, {len(x.columns)} příznaků "
          f"({data['target'].sum():.0f}× target=1)")
    ch_y_bi_chyb = data.isna().sum().sum()
    print(f"[train] počet chybějících hodnot: {int(ch_y_bi_chyb)}")

    # 1) výběr modelu + hyperparametrů (paralelní CV přes joblib)
    pipeline, report, doba_hledani = hledej_nejlepsi_model(
        x, y, pocet_folds=pocet_folds, seed=seed, n_jobs=n_jobs,
        max_kombinaci=max_kombinaci)

    # 2) ladění klasifikačního prahu na out-of-fold pravděpodobnostech
    skf = StratifiedKFold(n_splits=pocet_folds, shuffle=True, random_state=seed)
    listy = list(skf.split(x, y))
    proba_oof = oof_pravdepodobnosti(pipeline, x, y, listy, n_jobs=n_jobs)
    prah, mcc_oof = nalad_prah(y, proba_oof, rozliseni=rozliseni_prahu)
    mcc_oof_default = mcc_z_predikci(y, (proba_oof >= 0.5).astype(int))
    print(f"[train] prah={prah:.3f}: OOF MCC={mcc_oof:.4f} (práh 0.5 → {mcc_oof_default:.4f})")

    # 3) finální model na celých trénovacích datech
    pipeline.fit(x, y)

    # jen pro kontrolu: performance na trénovacích datech
    preds_in = (pipeline.predict_proba(x)[:, 1] >= prah).astype(int)
    tp, tn, fp, fn = matice_zamen(y, preds_in)
    print(f"[train] na trénovacích datech (in-sample, jen kontrola): "
          f"MCC={mcc(tp, tn, fp, fn):.4f}")

    souhrn = {
        "model": type(pipeline.named_steps["model"]).__name__,
        "parametry": {k: v for k, v in report[0]["parametry"].items()},
        "cv_mcc_prumer": report[0]["mcc_prumer"],
        "cv_mcc_sigma": report[0]["mcc_sigma"],
        "prah": prah,
        "oof_mcc": mcc_oof,
        "oof_mcc_prah_0_5": mcc_oof_default,
        "doba_hledani_s": doba_hledani,
        "pocet_vzorku": len(data),
        "sloupce": list(x.columns),
        "report": report[:10],
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    return pipeline, souhrn


def uloz_model(pipeline, souhrn: dict, models_dir: Path):
    """Uloží pipeline + práh + souhrn do jednoho souboru joblib."""
    models_dir.mkdir(parents=True, exist_ok=True)
    soubor = models_dir / "retinopatie_model.joblib"
    joblib.dump({"pipeline": pipeline,
                 "prah": souhrn["prah"],
                 "souhrn": {k: v for k, v in souhrn.items() if k != "report"},
                 "report_top": souhrn.get("report", [])[:10]},
                soubor, compress=3)
    return soubor


def main() -> None:
    parser = argparse.ArgumentParser(description="Trénování detekce retinopatie")
    parser.add_argument("--data", dest="data", help="cesta k trénovacím datům (CSV/XLSX)")
    args = parser.parse_args()

    konfig = _nacti_konfiguraci()
    _nastav_utf8_vystup()
    cesta_dat = Path(args.data) if args.data else ROOT / konfig["data_path"]

    print(f"[train] platforma: {platform.platform()}", flush=True)
    t0 = time.perf_counter()
    pipeline, souhrn = natrenuj(cesta_dat, konfig)

    soubor = uloz_model(pipeline, souhrn, ROOT / konfig["models_dir"])
    print(f"[train] model uložen: {soubor}")

    # log
    logs_dir = ROOT / konfig["logs_dir"]
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_cesta = logs_dir / f"trening_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    log_cesta.write_text(json.dumps(souhrn, indent=2, ensure_ascii=False, default=str),
                         encoding="utf-8")
    print(f"[train] log uložen: {log_cesta}")
    print(f"[train] hotovo za {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()

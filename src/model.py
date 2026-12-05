"""Definice modelů a paralelní hledání nejlepší konfigurace.

Hledání nejlepšího modelu i jednotlivé průchody křížové validace běží
paralelně pomocí ``joblib.Parallel`` (všech dostupných jader: n_jobs=-1).

Kandidáti :

- ``HistGradientBoostingClassifier`` – gradientní boosting histogramů,
  robustní vůči odlehlým hodnotám i chybějícím hodnotám,
- ``RandomForestClassifier`` – bagging lesů,
- ``ExtraTreesClassifier`` – extrémně randomizované lesy,
- ``LogisticRegression`` – lineární model po standardizaci příznaků; mřížka je
  vyladěna (L1 regularizace, C = 3; l1_ratio = 0 v ``_logreg`` dává L2).
"""
from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from src.preprocessing import sestav_pipeline


@dataclass
class Kandidat:
    """Jedna rodina modelu s mřížkou hyperparametrů ke zkoušení."""
    nazev: str
    sestroj: object          # funkce(dict) -> Pipeline
    mrizky: list[dict] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Kandidáti modelů
# ---------------------------------------------------------------------------


def _logreg(p: dict) -> LogisticRegression:
    """Logistická regrese: l1_ratio = 0 → L2 (lbfgs), l1_ratio > 0 → L1 / elastic net (saga)."""
    kw = dict(C=p["C"], max_iter=10000, tol=1e-4, random_state=p["seed"])
    if p["l1_ratio"] == 0.0:
        return LogisticRegression(**kw)
    return LogisticRegression(solver="saga", l1_ratio=p["l1_ratio"], **kw)


def _kandidati() -> list[Kandidat]:
    hgb = Kandidat(
        nazev="HistGradientBoosting",
        sestroj=lambda p: sestav_pipeline(
            HistGradientBoostingClassifier(
                max_iter=p["max_iter"], learning_rate=p["learning_rate"],
                max_leaf_nodes=p["max_leaf_nodes"], min_samples_leaf=p["min_samples_leaf"],
                l2_regularization=p["l2"], random_state=p["seed"], early_stopping=False)),
        mrizky=[
            {"max_iter": [300, 500], "learning_rate": [0.03, 0.08],
             "max_leaf_nodes": [8, 16], "min_samples_leaf": [10, 25],
             "l2": [0.0, 1.0], "seed": [42]},
            {"max_iter": [200, 800], "learning_rate": [0.05, 0.15],
             "max_leaf_nodes": [4, 31], "min_samples_leaf": [15, 40],
             "l2": [0.5], "seed": [42]},
        ],
    )
    rf = Kandidat(
        nazev="RandomForest",
        sestroj=lambda p: sestav_pipeline(
            RandomForestClassifier(
                n_estimators=p["n_stromu"], max_depth=p["max_hloubka"],
                min_samples_leaf=p["min_listu"], max_features=p["max_priznaku"],
                class_weight=p["vahy"], random_state=p["seed"], n_jobs=1)),
        mrizky=[
            {"n_stromu": [600, 1200], "max_hloubka": [None, 12],
             "min_listu": [1, 3], "max_priznaku": ["sqrt", 0.5],
             "vahy": [None, "balanced"], "seed": [42]},
        ],
    )
    et = Kandidat(
        nazev="ExtraTrees",
        sestroj=lambda p: sestav_pipeline(
            ExtraTreesClassifier(
                n_estimators=p["n_stromu"], max_depth=p["max_hloubka"],
                min_samples_leaf=p["min_listu"], max_features=p["max_priznaku"],
                class_weight=p["vahy"], random_state=p["seed"], n_jobs=1)),
        mrizky=[
            {"n_stromu": [600, 1200], "max_hloubka": [None, 16],
             "min_listu": [1, 3], "max_priznaku": ["sqrt", 0.7],
             "vahy": [None, "balanced"], "seed": [42]},
        ],
    )
    lr = Kandidat(
        nazev="LogisticRegression",
        sestroj=lambda p: sestav_pipeline(_logreg(p), linearni=True),
        mrizky=[
            # vyladěno: L1 (l1_ratio = 1) s C = 3 vychází nejlépe
            {"C": [3.0], "l1_ratio": [1.0], "seed": [42]},
        ],
    )
    return [hgb, rf, et, lr]


# ---------------------------------------------------------------------------
# Pomocné funkce paralelně spouštěné přes joblib
# ---------------------------------------------------------------------------


def mcc_z_predikci(y: np.ndarray, p: np.ndarray) -> float:
    """MCC z binárních predikcí (stejná definice jako v utils.metrics.mcc)."""
    tp = int(np.sum((y == 1) & (p == 1)))
    tn = int(np.sum((y == 0) & (p == 0)))
    fp = int(np.sum((y == 0) & (p == 1)))
    fn = int(np.sum((y == 1) & (p == 0)))
    jmenovatel = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return (tp * tn - fp * fn) / jmenovatel if jmenovatel > 0 else 0.0


def _ohodnot_split(pipeline: Pipeline, x_tr, y_tr, x_val, y_val) -> float:
    """Naučí pipeline na trénovací části a vrátí MCC na validační (práh 0.5)."""
    pipeline.fit(x_tr, y_tr)
    proba = pipeline.predict_proba(x_val)[:, 1]
    return mcc_z_predikci(y_val, (proba >= 0.5).astype(int))


def _vyhodnot_kombinaci(sestroj, parametry: dict, x, y, listy, n_jobs_cv: int):
    """Vyčísí pipeline v každém foldu křížové validace.

    Návrat : ``(střední MCC, sm. odchylka, parametry)``.
    """
    skore = Parallel(n_jobs=n_jobs_cv, backend="loky")(
        delayed(_ohodnot_split)(sestroj(parametry),
                                x.iloc[tr], y[tr], x.iloc[te], y[te])
        for tr, te in listy)
    skore = np.asarray(skore, dtype=float)
    return float(skore.mean()), float(skore.std()), dict(parametry)


def _rozsir_mrizku(mrizka: dict):
    """Vrátí všechny kombinace hodnot v mřížce hyperparametrů (grid search)."""
    klice = sorted(mrizka)
    for hodnoty in itertools.product(*(mrizka[k] for k in klice)):
        yield dict(zip(klice, hodnoty))


def _nahoda_z_mrizky(mrizka: dict, n: int, seed: int):
    """Náhodný výběr ``n`` kombinací z mřížky hyperparametrů (random search)."""
    vsechny = list(_rozsir_mrizku(mrizka))
    rng = np.random.default_rng(seed)
    if len(vsechny) <= n:
        return vsechny
    idx = rng.choice(len(vsechny), size=n, replace=False)
    return [vsechny[i] for i in idx]


# ---------------------------------------------------------------------------
# Hlavní hledání nejlepšího modelu
# ---------------------------------------------------------------------------


def hledej_nejlepsi_model(x: pd.DataFrame, y: np.ndarray, *, pocet_folds: int = 5,
                          seed: int = 42, n_jobs: int = -1,
                          max_kombinaci: int = 12, verbose: bool = True):
    """Provede výběr modelu + hyperparameter search paralelně přes joblib.

    Vrací : ``(nejlepsi_pipeline, report: list[dict], doba_vyhledani_s)``.
    """
    skf = StratifiedKFold(n_splits=pocet_folds, shuffle=True, random_state=seed)
    listy = list(skf.split(x, y))

    # Úlohy (rodina × kombinace parametrů); každá se pak uvnitř
    # _vyhodnot_kombinaci ještě větví na počet folds (dvouúrovňový paralelismus).
    tasky = []
    for k in _kandidati():
        kombinace: list[dict] = []
        for m in k.mrizky:
            kombinace += _nahoda_z_mrizky(m, max_kombinaci, seed=seed)
        for p in kombinace:
            tasky.append((k, p))

    if verbose:
        print(f"[hledej] počet úloh: {len(tasky)} ({pocet_folds} folds každá)")

    t0 = time.perf_counter()
    vysledky = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(_vyhodnot_kombinaci)(k.sestroj, p, x, y, listy,
                                     n_jobs_cv=max(2, pocet_folds))
        for k, p in tasky)
    doba = time.perf_counter() - t0

    report = []
    for (k, p), (prumer, sigma, parametry) in zip(tasky, vysledky):
        report.append({"model": k.nazev, "parametry": parametry,
                       "mcc_prumer": prumer, "mcc_sigma": sigma})
    report.sort(key=lambda r: r["mcc_prumer"], reverse=True)

    if verbose:
        print(f"[hledej] hotovo za {doba:.1f}s; top 3:")
        for r in report[:3]:
            print(f"  {r['model']:<22} MCC={r['mcc_prumer']:.4f} "
                  f"(±{r['mcc_sigma']:.4f}) {r['parametry']}")

    nejlepsi = report[0]
    kandidat = next(k for k in _kandidati() if k.nazev == nejlepsi["model"])
    pipeline = kandidat.sestroj(nejlepsi["parametry"])
    return pipeline, report, doba


def oof_pravdepodobnosti(pipeline: Pipeline, x: pd.DataFrame, y: np.ndarray,
                         listy, n_jobs: int) -> np.ndarray:
    """Paralelně spočte out-of-fold pravděpodobnosti třídy 1 (k ladění prahu)."""
    res = Parallel(n_jobs=n_jobs, backend="loky")(
        delayed(_oof_jeden)(pipeline, x, y, tr, te) for tr, te in listy)
    proba = np.zeros(len(y), dtype=float)
    for te, p in res:
        proba[te] = p
    return proba


def _oof_jeden(pipeline, x, y, tr, te):
    pipeline.fit(x.iloc[tr], y[tr])
    return te, pipeline.predict_proba(x.iloc[te])[:, 1]


def nalad_prah(y: np.ndarray, proba: np.ndarray, rozliseni: int = 181):
    """Najde pravděpodobnostní práh maximalizující MCC na OOF predikcích."""
    nej_prah, nej_mcc = 0.5, -1.0
    for prah in np.linspace(0.05, 0.95, rozliseni):
        mcc = mcc_z_predikci(y, (proba >= prah).astype(int))
        if mcc > nej_mcc:
            nej_prah, nej_mcc = float(prah), mcc
    return nej_prah, nej_mcc

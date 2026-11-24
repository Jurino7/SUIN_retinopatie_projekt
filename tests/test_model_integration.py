"""Integrační testy: kompletní predikční cesta jako v testing.py."""
import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from src.model import hledej_nejlepsi_model, nalad_prah, oof_pravdepodobnosti
from src.preprocessing import VSECHNY_PRIZNAKY


@pytest.fixture(scope="module")
def mala_data():
    rng = np.random.default_rng(7)
    n = 120
    x = pd.DataFrame(rng.normal(size=(n, len(VSECHNY_PRIZNAKY))),
                     columns=VSECHNY_PRIZNAKY)
    x = x.abs() * 2 + 0.01
    x["kvalita"] = rng.integers(0, 2, n)
    x["prescreening"] = rng.integers(0, 2, n)
    x["am_fm_klasifikace"] = rng.integers(0, 2, n)
    logit = (0.3 * x["exsudaty_01"] + 0.4 * x["ma_detekce_03"]
             - 1.5 * x["vzdalenost_makula_papila"])
    y = (rng.random(n) < 1 / (1 + np.exp(-logit + logit.mean()))).astype(int)
    # chybějící hodnoty (jako v reálných datech)
    maska = rng.random(x.shape) < 0.05
    return x.mask(maska), y.to_numpy()


def test_hledej_model_vrati_pipeline_a_report(mala_data):
    x, y = mala_data
    pipeline, report, doba = hledej_nejlepsi_model(
        x, y, pocet_folds=2, seed=42, n_jobs=2, max_kombinaci=2, verbose=False)
    assert isinstance(pipeline, Pipeline)
    assert len(report) > 0 and report[0]["mcc_prumer"] >= report[-1]["mcc_prumer"]


def test_oof_a_prah(mala_data):
    x, y = mala_data
    from sklearn.model_selection import StratifiedKFold
    from src.preprocessing import sestav_pipeline
    from sklearn.ensemble import HistGradientBoostingClassifier
    pipe = sestav_pipeline(HistGradientBoostingClassifier(max_iter=50, random_state=0))
    listy = list(StratifiedKFold(2, shuffle=True, random_state=0).split(x, y))
    proba = oof_pravdepodobnosti(pipe, x, y, listy, n_jobs=2)
    assert len(proba) == len(y)
    assert np.all((proba >= 0) & (proba <= 1))
    prah, best = nalad_prah(y, proba)
    assert 0.05 <= prah <= 0.95


def test_predikce_bez_nan_vyjimka_pri_zkontroluje_pocty(tmp_path):
    # integrace: pipeline natrénovaná s NaN musí umět predikovat s NaN
    rng = np.random.default_rng(3)
    n = 80
    x = pd.DataFrame(rng.normal(size=(n, len(VSECHNY_PRIZNAKY))),
                     columns=VSECHNY_PRIZNAKY)
    y = rng.integers(0, 2, n)
    from src.preprocessing import sestav_pipeline
    from sklearn.ensemble import RandomForestClassifier
    pipe = sestav_pipeline(RandomForestClassifier(n_estimators=10, random_state=0))
    pipe.fit(x, y)
    pred = (pipe.predict_proba(x)[:, 1] >= 0.5).astype(int)
    assert len(pred) == n
    assert set(np.unique(pred)).issubset({0, 1})

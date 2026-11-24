"""Jednotkové testy metrik a ladění klasifikačního prahu."""
import numpy as np

from src.model import mcc_z_predikci, nalad_prah
from utils import matice_zamen, mcc


def test_matice_zamen_znama_konfigurace():
    y = np.array([0, 0, 0, 1, 1, 1, 1, 1])
    p = np.array([0, 0, 1, 1, 1, 1, 1, 0])
    assert matice_zamen(y, p) == (4, 2, 1, 1)   # (tp, tn, fp, fn)


def test_mcc_dokonala_predikce():
    y = np.array([0, 0, 1, 1])
    assert mcc(*matice_zamen(y, y)) == 1.0


def test_mcc_konstantni_predikce_je_nula():
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.ones_like(y)                     # všude 1 → definice nedává smysl
    tp, tn, fp, fn = matice_zamen(y, p)
    assert mcc(tp, tn, fp, fn) == 0.0


def test_mcc_z_predikci_odpovida_utils():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    p = rng.integers(0, 2, 200)
    ours = mcc_z_predikci(y, p)
    tp, tn, fp, fn = matice_zamen(y, p)
    assert abs(ours - mcc(tp, tn, fp, fn)) < 1e-12


def test_nalad_prah_najde_vylepseni():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 400)
    proba = np.clip(y * 0.25 + rng.normal(0.5, 0.2, 400), 0, 1)
    prah, best = nalad_prah(y, proba)
    assert 0.05 <= prah <= 0.95
    assert best > 0.0
    # cílová data mají signál, dobrý práh musí dát lepší MCC než náhoda
    assert mcc_z_predikci(y, (proba >= prah).astype(int)) >= best - 1e-12

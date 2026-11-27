"""Jednotkové testy předzpracování (FeatureBuilder)."""
import numpy as np
import pandas as pd
import pytest

from src.preprocessing import (BIN_CLE, EX_COLS, MA_COLS, FeatureBuilder,
                              VSECHNY_PRIZNAKY, rozdel_data)


def _ukazkova_data(n: int = 100, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data = pd.DataFrame({
        "kvalita": rng.integers(0, 2, n),
        "prescreening": rng.integers(0, 2, n),
        "am_fm_klasifikace": rng.integers(0, 2, n),
        "vzdalenost_makula_papila": rng.normal(0.52, 0.03, n),
        "prumer_papily": rng.normal(0.11, 0.02, n),
    })
    for i, c in enumerate(MA_COLS, 1):
        data[c] = rng.poisson(30 - 2 * i, n) + 1
    for c in EX_COLS:
        data[c] = np.abs(rng.normal(0, 10, n))
    # 30 % chybějících hodnot, jako v reálných datech
    maska = rng.random(data.shape) < 0.3
    maska[:, [0, 1, 2]] = False          # binární příznaky nemají NaN
    return data.mask(maska)


def test_feature_builder_poskytuje_vsechny_sloupce():
    fb = FeatureBuilder()
    x = _ukazkova_data()
    out = fb.fit_transform(x)
    assert list(out.columns) == list(fb.get_feature_names_out())
    # odvozené příznaky musí být přítomny
    novy = {"ma_prumer", "ma_max", "exsudaty_soucet_log", "ma_01_pap", "exsudaty_tvar"}
    assert novy.issubset(out.columns)


def test_transform_neodstrani_radek_a_zvladne_nan():
    fb = FeatureBuilder()
    x = _ukazkova_data(80)
    fb.fit(x)
    out = fb.transform(_ukazkova_data(37, seed=1))
    assert len(out) == 37
    assert out["ma_prumer"].notna().all()


def test_winsorizace_tlumi_odlehle_hodnoty():
    fb = FeatureBuilder()
    x = _ukazkova_data(500)
    fb.fit(x)
    extr = x.copy()
    extr.loc[0, EX_COLS[0]] = 1e6      # absurdní odlehlá hodnota
    out = fb.transform(extr)
    horni = fb.horni_[fb.ciselne_sloupce_.index(EX_COLS[0])]
    assert out.loc[0, EX_COLS[0]] == pytest.approx(horni)


def test_fit_uzna_pouze_trenovaci_parametry():
    fb1 = FeatureBuilder().fit(_ukazkova_data(400, seed=1))
    fb2 = FeatureBuilder().fit(_ukazkova_data(400, seed=2))
    # jiné trénovací sady musí dát jinak naučené hranice
    assert not np.allclose(fb1.horni_, fb2.horni_)


def test_binarni_pri_znaky_bez_zmeny():
    fb = FeatureBuilder()
    x = _ukazkova_data(100)
    out = fb.fit_transform(x)
    for c in BIN_CLE:
        assert set(out[c].dropna().unique()).issubset({0, 1})


def test_rozdel_data_85_15_stratifikovane():
    data = _ukazkova_data(802)
    data["target"] = np.r_[np.zeros(378, dtype=int), np.ones(424, dtype=int)]
    tren, test = rozdel_data(data, test_ratio=0.15, seed=42)

    # poměr 85/15 a nic se neztratilo ani nezduplikovalo
    assert len(tren) + len(test) == len(data)
    assert len(test) == pytest.approx(len(data) * 0.15, abs=1)
    assert not (set(map(tuple, tren.values)) & set(map(tuple, test.values)))

    # stratifikace zachovala poměr tříd v obou částech
    podil_orig = data["target"].mean()
    assert test["target"].mean() == pytest.approx(podil_orig, abs=0.05)
    assert tren["target"].mean() == pytest.approx(podil_orig, abs=0.05)

    # opakovatelnost se stejným seedem
    tren2, test2 = rozdel_data(data, test_ratio=0.15, seed=42)
    assert tren.equals(tren2) and test.equals(test2)


def test_rozdel_data_odmita_neplatny_pomer():
    data = _ukazkova_data(20)
    data["target"] = np.r_[np.zeros(10, dtype=int), np.ones(10, dtype=int)]
    with pytest.raises(ValueError):
        rozdel_data(data, test_ratio=0.5)

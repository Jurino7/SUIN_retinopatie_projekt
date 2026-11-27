"""Předzpracování dat pro detekci diabetické retinopatie.

Poskytuje :

- seznamy sloupců jednotlivých skupin příznaků,
- ``rozdel_data`` : stratifikované rozdělení dat na trénovací a testovací
  část (výchozí poměr 85/15), které se provádí jako první krok – ještě
  před výpočtem statistických testů i křížové validace, aby se testovací
  data nikdy nepodílela na žádném učení ani analýze,
- ``FeatureBuilder`` : ošetření odlehlých hodnot + odvozené příznaky
  (agregace úrovní detektorů ma/exsudátů, log-transformace, normalizace
  dávek počtech papilou apod.),
- ``sestav_kroky`` / ``linearni_kroky`` : šablony fronty transformátorů
  pro jednotlivé rodiny modelů.

Veškeré parametry (hranice pro winsorizaci, statistiky pro imputaci) se učí
pouze na trénovacích datech, aby nedocházelo k úniku informace z validační /
testovací části dat. Transformace nikdy neodstraní řádek – predikce musí
vzniknout pro každý vstupní vzorek.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

# ---------------------------------------------------------------------------
# Skupiny sloupců (viz zadání / datový slovník)
# ---------------------------------------------------------------------------

BIN_CLE = ("kvalita", "prescreening", "am_fm_klasifikace")

MA_COLS = [f"ma_detekce_{i:02d}" for i in range(1, 7)]
EX_COLS = [f"exsudaty_{i:02d}" for i in range(1, 9)]
DIST_COLS = ["vzdalenost_makula_papila", "prumer_papily"]

VSECHNY_PRIZNAKY = ["kvalita", "prescreening", *MA_COLS, *EX_COLS,
                    "vzdalenost_makula_papila", "prumer_papily", "am_fm_klasifikace"]

# ---------------------------------------------------------------------------
# Rozdělení dat na trénovací a testovací část
# ---------------------------------------------------------------------------


def rozdel_data(data: pd.DataFrame, test_ratio: float = 0.15,
                seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratifikovaně rozdělí data na trénovací a testovací část.

    Rozdělení je PRVNÍ krok předzpracování: spustí se ještě před výpočtem
    statistických testů a křížové validace, takže testovací část zůstane
    zcela nedotčená a nepodílí se na žádné analýze ani ladění.

    Návrat : ``(trenovaci_df, testovaci_df)`` – obě části mají obnovený
    index ``0..n-1``. Výchozí poměr je 85 % trénovací / 15 % testovací.
    """
    if not 0.0 < test_ratio < 0.5:
        raise ValueError("test_ratio musí být v rozsahu (0, 0.5).")
    trenovaci, testovaci = train_test_split(
        data, test_size=test_ratio, random_state=seed, stratify=data["target"])
    return trenovaci.reset_index(drop=True), testovaci.reset_index(drop=True)

# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Transformace příznaků učená na trénovacích datech.

    - winsorizace: jednosměrné oříznutí extrémních hodnot na kvantilech
      naučených na trénovacích datech (testovací řádky se nikdy neodstraní),
    - agregace úrovní spolehlivosti detektorů ma_detekce_* a exsudaty_*,
    - logaritmická transformace silně zešikmených, nezáporných příznaků,
    - normalizace dávek mikroaneurysmat průměrem tepny (prumer_papily),
      analogicky k normalizaci exsudátů normalizované ROI.
    """

    def __init__(self, kvantil_dolni: float = 0.005, kvantil_horni: float = 0.995):
        self.kvantil_dolni = kvantil_dolni
        self.kvantil_horni = kvantil_horni

    # -- fit ----------------------------------------------------------------

    def fit(self, X, y=None):
        X = pd.DataFrame(X).copy()
        # winsorizace se učí jen na numerických (nebinárních) sloupcích.
        cisla = [c for c in X.columns if c not in BIN_CLE]
        hodnoty = X[cisla].to_numpy(dtype=float)
        self.dolni_ = np.nanquantile(hodnoty, self.kvantil_dolni, axis=0)
        self.horni_ = np.nanquantile(hodnoty, self.kvantil_horni, axis=0)
        self.ciselne_sloupce_ = list(cisla)
        self.output_sloupce_ = list(self._vystupni_sloupce(X.columns))
        return self

    # -- transform ----------------------------------------------------------

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        X.index = pd.RangeIndex(len(X))   # ochrana před nesourodými indexy štítkových dat
        hranice = dict(zip(self.ciselne_sloupce_, zip(self.dolni_, self.horni_)))
        for col, (lo, hi) in hranice.items():
            X[col] = X[col].clip(lower=lo, upper=hi)

        zakl = [c for c in self.ciselne_sloupce_ + list(BIN_CLE) if c in X.columns]
        out = X[zakl].copy()

        # agregace úrovní spolehlivosti detektoru mikroaneurysmat
        ma = X[MA_COLS]
        out["ma_prumer"] = ma.mean(axis=1)
        out["ma_max"] = ma.max(axis=1)
        out["ma_std"] = ma.std(axis=1)
        # 1. úroveň je nejméně přísná, 6. nejvíce; rozdíl zachycuje "velmi
        # pochybná" mikroaneurysmata, která jen nejpřísnější nastavení vyradí.
        out["ma_pochybe"] = ma["ma_detekce_01"] - ma["ma_detekce_06"]

        # agregace exsudátů (log1p tlmí šikmost a produkty s velkými výjimkami)
        ex = X[EX_COLS].clip(lower=0.0)
        log_ex = np.log1p(ex)
        for i in range(1, 9):
            out[f"exsudaty_{i:02d}_log"] = log_ex[f"exsudaty_{i:02d}"]
        out["exsudaty_soucet_log"] = np.log1p(ex.sum(axis=1))
        out["exsudaty_max_log"] = np.log1p(ex.max(axis=1))
        out["exsudaty_stredni_log"] = np.log1p(
            ex[["exsudaty_02", "exsudaty_03", "exsudaty_04"]].sum(axis=1)
        )

        # normalizace dávek mikroaneurysmat průměrem tepny (prumer_papily)
        pap = X["prumer_papily"].replace(0.0, np.nan)
        for i in range(1, 7):
            out[f"ma_{i:02d}_pap"] = X[f"ma_detekce_{i:02d}"] / pap

        # velikost léze v relativní škále
        out["exsudaty_tvar"] = ex.sum(axis=1) * X["prumer_papily"]

        return out

    # -- pomocné ------------------------------------------------------------

    def _vystupni_sloupce(self, vstupni):
        vstupni = list(vstupni)
        cisla = [c for c in vstupni if c not in BIN_CLE]
        out = cisla + [c for c in BIN_CLE if c in vstupni]
        out += ["ma_prumer", "ma_max", "ma_std", "ma_pochybe"]
        out += [f"exsudaty_{i:02d}_log" for i in range(1, 9)]
        out += ["exsudaty_soucet_log", "exsudaty_max_log", "exsudaty_stredni_log"]
        out += [f"ma_{i:02d}_pap" for i in range(1, 7)]
        out += ["exsudaty_tvar"]
        return out

    # -- opakovatelné výstupy ----------------------------------------------

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.output_sloupce_, dtype=object)


# ---------------------------------------------------------------------------
# Šablony transformátorů před modelem
# ---------------------------------------------------------------------------


def sestav_kroky(jmeno_skaleru: str) -> list[tuple]:
    """Vrátí list transformátorů s volitelným skalováním.

    Modelo citlivá na měřítko (lineární) dostanou i ``RobustScaler`` /
    ``StandardScaler``; odlehlé hodnoty už je ale ve FeatureBuilder
    winsorizovány.
    """
    skaler = {"robust": RobustScaler,
              "standard": StandardScaler}.get(jmeno_skaleru)
    if skaler is not None:
        return [("fe", FeatureBuilder()),
                ("imputer", SimpleImputer(strategy="median")),
                ("skaler", skaler())]
    return [("fe", FeatureBuilder()),
            ("imputer", SimpleImputer(strategy="median"))]


def linearni_kroky() -> list[tuple]:
    """Pipeline pro lineární model: winsorizace → imputace → StandardScaler."""
    return [("fe", FeatureBuilder()),
            ("imputer", SimpleImputer(strategy="median")),
            ("skaler", StandardScaler())]


def sestav_pipeline(model, jmeno_skaleru: str | None = None, linearni: bool = False) -> Pipeline:
    """Zabalí daný model do Pipeline s předzpracováním."""
    kroky = linearni_kroky() if linearni else sestav_kroky(jmeno_skaleru or "none")
    kroky.append(("model", model))
    return Pipeline(kroky)

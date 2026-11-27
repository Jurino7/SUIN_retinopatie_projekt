"""Rychlý experiment 2: imputace (medián vs. KNN) u lineárního modelu."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PowerTransformer, RobustScaler

from src.model import _oof_jeden, mcc_z_predikci
from src.preprocessing import FeatureBuilder, rozdel_data

data = pd.read_csv('data/ocni_nalez.csv')
# testovací část se oddělí PŘED křížovou validací a CV běží jen na trénovací
tren_data, _ = rozdel_data(data, test_ratio=0.15, seed=42)
x, y = tren_data.drop(columns=['target']), tren_data['target'].to_numpy(int)
listy = list(StratifiedKFold(5, shuffle=True, random_state=42).split(x, y))


def sestroj(imputer, skaler):
    kroky = [('fe', FeatureBuilder())]
    if skaler is not None:
        kroky.append(('skaler', skaler))
    kroky.append(('imputer', imputer))
    kroky.append(('mocnina', PowerTransformer(method='yeo-johnson')))
    kroky.append(('model', LogisticRegression(C=10, max_iter=5000)))
    return Pipeline(kroky)


kandidati = {
    'median':            sestroj(SimpleImputer(strategy='median'), None),
    'median+robust':     sestroj(SimpleImputer(strategy='median'), RobustScaler()),
    'knn7+robust':       sestroj(KNNImputer(n_neighbors=7), RobustScaler()),
    'knn15+robust':      sestroj(KNNImputer(n_neighbors=15), RobustScaler()),
}


def cv_mcc(pipeline, prah=0.5):
    skore = []
    for tr, te in listy:
        _, p = _oof_jeden(pipeline, x, y, tr, te)
        skore.append(mcc_z_predikci(y[te], (p >= prah).astype(int)))
    return float(np.mean(skore))


if __name__ == '__main__':
    for nazev, pip in kandidati.items():
        print(f'{nazev:<16} MCC={cv_mcc(pip):.4f}', flush=True)

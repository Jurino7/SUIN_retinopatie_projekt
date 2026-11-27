"""Rychlý experiment: výběr příznaků + soft-voting ensemble ( orientační CV )."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier,
                              VotingClassifier)
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from src.model import _oof_jeden, mcc_z_predikci
from src.preprocessing import linearni_kroky, rozdel_data, sestav_pipeline

data = pd.read_csv('data/ocni_nalez.csv')
# testovací část se oddělí PŘED křížovou validací a CV běží jen na trénovací
tren_data, _ = rozdel_data(data, test_ratio=0.15, seed=42)
x, y = tren_data.drop(columns=['target']), tren_data['target'].to_numpy(int)
listy = list(StratifiedKFold(5, shuffle=True, random_state=42).split(x, y))


def cv_mcc(pipeline):
    skore = []
    for tr, te in listy:
        _, p = _oof_jeden(pipeline, x, y, tr, te)
        skore.append(mcc_z_predikci(y[te], (p >= 0.5).astype(int)))
    return float(np.mean(skore))


lr_sel =  Pipeline(linearni_kroky() + [
    ('sel', SelectKBest(f_classif, k=15)),
    ('model', LogisticRegression(C=10, max_iter=5000))])

hgb_nonan = Pipeline([('model', HistGradientBoostingClassifier(
    max_iter=400, learning_rate=0.05, max_leaf_nodes=8, random_state=42))])

vc = VotingClassifier([
    ('lr', Pipeline(linearni_kroky() + [('model', LogisticRegression(C=10, max_iter=5000))])),
    ('et', sestav_pipeline(ExtraTreesClassifier(n_estimators=800, max_features='sqrt',
                                                class_weight='balanced', random_state=42))),
    ('hgb', sestav_pipeline(HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=8,
        l2_regularization=1.0, random_state=42))),
], voting='soft', n_jobs=3)

kandidati = {
    'lr_k15': lr_sel,
    'hgb_native_nan': hgb_nonan,
    'voting_soft': vc,
}

if __name__ == '__main__':
    for nazev, pip in kandidati.items():
        print(f'{nazev:<16} MCC={cv_mcc(pip):.4f}', flush=True)

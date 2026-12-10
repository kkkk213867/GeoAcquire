from __future__ import annotations

import numpy as np
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.model_selection import train_test_split

from geoacquire.chem import morgan_features
from geoacquire.metrics import classification_metrics, regression_metrics


def fit_ecfp_lightgbm(
    train_df,
    test_df,
    task_type: str,
    seed: int,
    radius: int = 2,
    n_bits: int = 2048,
    sample_n: int | None = None,
    model_params: dict | None = None,
) -> dict:
    model_params = dict(model_params or {})
    train = train_df.dropna(subset=["smiles", "y"]).copy()
    test = test_df.dropna(subset=["smiles", "y"]).copy()
    if sample_n and len(train) > sample_n:
        train = train.sample(sample_n, random_state=seed)
    if sample_n and len(test) > max(500, sample_n // 3):
        test = test.sample(max(500, sample_n // 3), random_state=seed)

    x = morgan_features(train["smiles"].astype(str).tolist(), radius=radius, n_bits=n_bits)
    y = train["y"].to_numpy()
    x_test = morgan_features(test["smiles"].astype(str).tolist(), radius=radius, n_bits=n_bits)
    y_test = test["y"].to_numpy()
    if task_type == "classification":
        y = y.astype(int)
        y_test = y_test.astype(int)
        x_tr, x_val, y_tr, y_val = train_test_split(
            x, y, test_size=0.15, random_state=seed, stratify=y if len(set(y)) > 1 else None
        )
        model = LGBMClassifier(random_state=seed, n_jobs=8, verbose=-1, **model_params)
        model.fit(
            x_tr,
            y_tr,
            eval_set=[(x_val, y_val)],
            eval_metric="auc",
        )
        score = model.predict_proba(x_test)[:, 1]
        metrics = classification_metrics(y_test, score)
    else:
        x_tr, x_val, y_tr, y_val = train_test_split(x, y, test_size=0.15, random_state=seed)
        model = LGBMRegressor(random_state=seed, n_jobs=8, verbose=-1, **model_params)
        model.fit(
            x_tr,
            y_tr,
            eval_set=[(x_val, y_val)],
            eval_metric="l1",
        )
        pred = model.predict(x_test)
        metrics = regression_metrics(y_test, pred)
    metrics.update(
        {
            "train_n": int(len(train)),
            "test_n": int(len(test)),
            "feature": f"ECFP{radius}_{n_bits}",
            "model": "LightGBM",
            "seed": int(seed),
        }
    )
    return metrics

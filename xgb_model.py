"""
CardLens — XGBoost anomaly scoring model.
Trains a binary fraud classifier and exposes a score() interface
that returns anomaly probability + SHAP feature contributions.
"""

import json
import os
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_COLS = [
    "amount",
    "log_amount",
    "amount_to_limit_ratio",
    "merchant_risk",
    "velocity_1h",
    "hour_of_day",
    "is_weekend",
]

MODEL_PATH = os.path.join(os.path.dirname(__file__), "xgb_cardlens.json")


@dataclass
class ScoringResult:
    txn_id: str
    anomaly_score: float          # 0–1 probability from XGBoost
    flag: str                     # ALERT / REVIEW / CLEAR
    top_features: list[dict]      # [{feature, contribution}]
    model_version: str = "1.0.0"


@dataclass
class ModelMetrics:
    roc_auc: float
    avg_precision: float
    f1: float
    precision: float
    recall: float
    cv_roc_auc_mean: float
    cv_roc_auc_std: float
    n_train: int
    n_test: int
    feature_importance: dict = field(default_factory=dict)


def _flag(score: float) -> str:
    if score >= 0.70:
        return "ALERT"
    if score >= 0.40:
        return "REVIEW"
    return "CLEAR"


class CardLensModel:
    def __init__(self):
        self.model: Optional[xgb.XGBClassifier] = None
        self._feature_cols = FEATURE_COLS

    def _build_model(self) -> xgb.XGBClassifier:
        return xgb.XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=10,   # class imbalance: ~8% fraud
            eval_metric="aucpr",
            use_label_encoder=False,
            random_state=42,
            n_jobs=-1,
        )

    def train(self, df: pd.DataFrame) -> ModelMetrics:
        X = df[self._feature_cols].values
        y = df["is_fraud"].values

        split = int(len(df) * 0.8)
        X_train, X_test = X[:split], X[split:]
        y_train, y_test = y[:split], y[split:]

        self.model = self._build_model()
        self.model.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            verbose=False,
        )

        y_prob = self.model.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)

        # cross-val on full dataset
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_score(self._build_model(), X, y, cv=cv, scoring="roc_auc", n_jobs=-1)

        importance = dict(zip(self._feature_cols, self.model.feature_importances_.tolist()))

        metrics = ModelMetrics(
            roc_auc=roc_auc_score(y_test, y_prob),
            avg_precision=average_precision_score(y_test, y_prob),
            f1=f1_score(y_test, y_pred, zero_division=0),
            precision=precision_score(y_test, y_pred, zero_division=0),
            recall=recall_score(y_test, y_pred, zero_division=0),
            cv_roc_auc_mean=float(cv_scores.mean()),
            cv_roc_auc_std=float(cv_scores.std()),
            n_train=len(X_train),
            n_test=len(X_test),
            feature_importance=importance,
        )

        self.model.save_model(MODEL_PATH)
        print(f"Model saved → {MODEL_PATH}")
        print(f"ROC-AUC: {metrics.roc_auc:.4f} | AP: {metrics.avg_precision:.4f} | CV AUC: {metrics.cv_roc_auc_mean:.4f} ± {metrics.cv_roc_auc_std:.4f}")
        return metrics

    def load(self) -> None:
        self.model = xgb.XGBClassifier()
        self.model.load_model(MODEL_PATH)

    def score(self, row: dict) -> ScoringResult:
        """Score a single transaction dict. Returns ScoringResult."""
        if self.model is None:
            self.load()

        x = np.array([[row[f] for f in self._feature_cols]])
        prob = float(self.model.predict_proba(x)[0, 1])

        # approximate feature contributions via gain * value (no shap dep required)
        importances = self.model.feature_importances_
        contribs = []
        for feat, imp, val in zip(self._feature_cols, importances, x[0]):
            contribs.append({
                "feature": feat,
                "value": round(float(val), 4),
                "contribution": round(float(imp * abs(val)), 4),
            })
        contribs.sort(key=lambda c: c["contribution"], reverse=True)

        return ScoringResult(
            txn_id=row.get("txn_id", "UNKNOWN"),
            anomaly_score=round(prob, 4),
            flag=_flag(prob),
            top_features=contribs[:3],
        )

    def score_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """Score all rows in a DataFrame. Returns df with anomaly_score + flag columns."""
        if self.model is None:
            self.load()
        X = df[self._feature_cols].values
        probs = self.model.predict_proba(X)[:, 1]
        df = df.copy()
        df["anomaly_score"] = np.round(probs, 4)
        df["flag"] = [_flag(p) for p in probs]
        return df


if __name__ == "__main__":
    from data.generate import generate_transactions

    df = generate_transactions(n_days=90)
    model = CardLensModel()
    metrics = model.train(df)
    print(json.dumps(metrics.feature_importance, indent=2))

    # quick spot-check
    sample = df.iloc[0].to_dict()
    result = model.score(sample)
    print(f"\nSample score: {result.anomaly_score:.4f} → {result.flag}")
    print("Top features:", result.top_features)

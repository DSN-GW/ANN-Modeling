"""Reusable XGBoost classifier; serialized separately for each model ID."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
from .model_config import XGB_PARAMS, RANDOM_STATE


class XGBoostClassifier:
    def __init__(self, features=None):
        self.feature_names = list(features) if features is not None else None
        self.model = None  # Pipeline(StandardScaler, XGBClassifier)
        self.feature_importance = None

    def prepare_features(self, df, target="td_or_asd"):
        if self.feature_names is None:
            raise ValueError("Set feature_names explicitly for the model family.")
        missing = set(self.feature_names + [target]) - set(df.columns)
        if missing:
            raise ValueError(f"Missing feature/target columns: {sorted(missing)}")
        raw = df[self.feature_names]
        text_cols = [c for c in raw if not pd.api.types.is_numeric_dtype(raw[c])]
        if text_cols:
            raise ValueError(
                f"Non-numeric feature columns: {text_cols}. "
                "Use NLP_FEATURES in model_config.py rather than the raw "
                "free_response_TDprof_norm column."
            )
        X = raw.apply(pd.to_numeric, errors="raise").copy()
        return X, df[target].copy()

    def train_model(self, X, y, random_state=RANDOM_STATE):
        if self.feature_names is None:
            self.feature_names = list(X.columns)
        X = X[self.feature_names]
        if y.nunique() != 2:
            raise ValueError("Training set must contain both binary classes.")
        minority_count = int(y.value_counts().min())
        folds = min(5, minority_count)
        if folds < 2:
            raise ValueError("Need at least two samples of each class for stratified CV.")
        params = dict(XGB_PARAMS, random_state=random_state)
        self.model = Pipeline([
            ("scaler", StandardScaler()),
            ("xgb", xgb.XGBClassifier(**params)),
        ])
        cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state)
        cv_scores = cross_val_score(self.model, X, y, scoring="accuracy", cv=cv)
        self.model.fit(X, y)
        importance = self.model.named_steps["xgb"].feature_importances_
        self.feature_importance = dict(zip(self.feature_names, importance.tolist()))
        return {
            "cv_accuracy_mean": float(cv_scores.mean()),
            "cv_accuracy_std": float(cv_scores.std()),
            "cv_scores": cv_scores.tolist(),
            "cv_folds": folds,
            "n_features": len(self.feature_names),
            "feature_names": self.feature_names,
        }

    def get_feature_importance_sorted(self, top_n=20):
        return sorted((self.feature_importance or {}).items(), key=lambda v: v[1], reverse=True)[:top_n]

    def save_model(self, model_dir):
        dest = Path(model_dir)
        dest.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, dest / "model.joblib")
        (dest / "feature_names.json").write_text(json.dumps(self.feature_names, indent=2))
        (dest / "feature_importance.json").write_text(json.dumps(self.feature_importance, indent=2))

    def load_model(self, model_dir):
        folder = Path(model_dir)
        self.model = joblib.load(folder / "model.joblib")
        self.feature_names = json.loads((folder / "feature_names.json").read_text())
        imp = folder / "feature_importance.json"
        self.feature_importance = json.loads(imp.read_text()) if imp.exists() else None
        return self

    @property
    def scaler(self):
        return self.model.named_steps["scaler"]

    @property
    def booster(self):
        return self.model.named_steps["xgb"]

    def predict(self, X):
        if self.model is None:
            raise ValueError("Train or load the model first")
        X = X[self.feature_names]
        return self.model.predict(X), self.model.predict_proba(X)

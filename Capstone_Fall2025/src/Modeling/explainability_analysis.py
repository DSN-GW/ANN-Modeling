"""Basic model-level contributions and class-specific feature means."""
import json
import pandas as pd
from .model_config import TARGET, model_dir
from .xgboost_model import XGBoostClassifier


class ExplainabilityAnalyzer:
    def __init__(self, model_id):
        self.model_id = model_id
        self.classifier = XGBoostClassifier().load_model(model_dir(model_id))

    def analyze(self, df):
        X, y = self.classifier.prepare_features(df)
        td = X.loc[y == 0].mean(numeric_only=True).to_dict()
        asd = X.loc[y == 1].mean(numeric_only=True).to_dict()
        result = {
            "model_id": self.model_id,
            "model_performance": {"total_features": X.shape[1], "sample_size": len(X)},
            "top_features": self.classifier.get_feature_importance_sorted(),
            "td_vs_asd_patterns": {"TD": td, "ASD": asd},
        }
        folder = model_dir(self.model_id) / "explainability"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "explainability_analysis.json").write_text(json.dumps(result, indent=2))
        return result


def run_explainability_analysis(model_id, df):
    return ExplainabilityAnalyzer(model_id).analyze(df)

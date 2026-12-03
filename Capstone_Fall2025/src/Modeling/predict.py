"""Run predictions for any saved family/subfamily model."""
import argparse
import json
import pandas as pd
from .model_config import MODEL_IDS, TARGET, model_dir
from .xgboost_model import XGBoostClassifier


class ModelPredictor:
    def __init__(self, model_id):
        self.model_id = model_id
        self.classifier = XGBoostClassifier().load_model(model_dir(model_id))

    def predict_batch(self, df, already_preprocessed=True):
        if not already_preprocessed:
            from .data_preprocessor import process_features
            df = process_features(df)
        X = df[self.classifier.feature_names].apply(pd.to_numeric, errors="raise")
        labels, probs = self.classifier.predict(X)
        results = df.copy()
        results["predicted_td_or_asd"] = labels
        results["prediction_probability"] = probs[:, 1]
        return results


def predict_from_file(model_id, file_path, preprocessed=True):
    pred = ModelPredictor(model_id)
    result = pred.predict_batch(pd.read_csv(file_path), already_preprocessed=preprocessed)
    dest = model_dir(model_id) / "predictions"
    dest.mkdir(parents=True, exist_ok=True)
    result.to_csv(dest / "predictions.csv", index=False)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODEL_IDS, required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--raw", action="store_true", help="Input needs NLP feature extraction")
    args = parser.parse_args()
    print(predict_from_file(args.model, args.data, preprocessed=not args.raw).head())

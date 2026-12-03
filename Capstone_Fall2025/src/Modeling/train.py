"""Usage: python -m Modeling.train [--model 1-2] [--preprocess]"""
import argparse
import json
from datetime import datetime
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, confusion_matrix, classification_report
from .model_config import FEATURE_SETS, MODEL_IDS, RESULTS_DIR, TARGET, PREPROCESSED_FILE, model_dir
from .data_splitter import create_data_splits
from .xgboost_model import XGBoostClassifier


def evaluate(clf, test_df):
    if test_df.empty:
        return {"status": "empty_test"}, pd.DataFrame()
    X, y = clf.prepare_features(test_df)
    pred, prob = clf.predict(X)
    res = {"status": "ok", "test_accuracy": float(accuracy_score(y, pred)),
           "test_f1": float(f1_score(y, pred, zero_division=0)),
           "test_precision": float(precision_score(y, pred, zero_division=0)),
           "test_recall": float(recall_score(y, pred, zero_division=0)),
           "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
           "classification_report": classification_report(y, pred, labels=[0, 1], output_dict=True, zero_division=0)}
    res["test_roc_auc"] = float(roc_auc_score(y, prob[:, 1])) if y.nunique() == 2 else None
    predictions = test_df.copy()
    predictions["predicted_td_or_asd"] = pred
    predictions["prediction_probability"] = prob[:, 1]
    return res, predictions


def train_one_model(model_id, splits, split_info):
    family, strategy = model_id.split("-")
    train_df, test_df = splits[strategy]
    folder = model_dir(model_id)
    folder.mkdir(parents=True, exist_ok=True)
    counts = split_info["strategies"][strategy]
    record = {"model_id": model_id, "family": family, "strategy": strategy,
              "n_train": len(train_df), "n_test": len(test_df),
              "n_features": len(FEATURE_SETS[family]), "status": "pending"}
    if not counts["valid_train"] or not counts["valid_test"]:
        record.update(status="skipped", reason=f"Invalid split: {counts}")
    else:
        try:
            clf = XGBoostClassifier(FEATURE_SETS[family])
            X, y = clf.prepare_features(train_df)
            training = clf.train_model(X, y)
            clf.save_model(folder)
            from .visualization import save_class_distribution_data
            save_class_distribution_data(model_id, train_df, test_df)
            test_metrics, predictions = evaluate(clf, test_df)
            predictions.to_csv(folder / "test_predictions.csv", index=False)
            (folder / "training_results.json").write_text(json.dumps(training, indent=2))
            (folder / "test_results.json").write_text(json.dumps(test_metrics, indent=2))
            (folder / "split_info.json").write_text(json.dumps({"overlap_min": split_info["overlap_min"], "overlap_max": split_info["overlap_max"], **counts}, indent=2))
            try:
                from .explainability_analysis import run_explainability_analysis
                from .visualization import create_visualizations
                run_explainability_analysis(model_id, train_df)
                create_visualizations(model_id)
            except Exception as viz_exc:
                print(f"{model_id}: visualization warning: {viz_exc}")
            record.update(status="ok", cv_accuracy=training["cv_accuracy_mean"],
                          cv_std=training["cv_accuracy_std"], **{k: v for k, v in test_metrics.items() if k.startswith("test_")})
        except (ValueError, KeyError) as exc:
            record.update(status="skipped", reason=str(exc))
    (folder / "run_summary.json").write_text(json.dumps(record, indent=2))
    print(f"{model_id}: {record['status']}" + (f" ({record.get('reason')})" if record['status'] != 'ok' else ""))
    return record


def train_all_models(master_df, model_ids=None):
    splits, split_info = create_data_splits(master_df)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "fsr_split_summary.json").write_text(json.dumps(split_info, indent=2))
    selected = model_ids or MODEL_IDS
    if any(mid not in MODEL_IDS for mid in selected):
        raise ValueError(f"Unknown model ID. Valid IDs: {MODEL_IDS}")
    rows = [train_one_model(mid, splits, split_info) for mid in selected]
    summary = pd.DataFrame(rows)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary.to_csv(RESULTS_DIR / f"model_comparison_{stamp}.csv", index=False)
    try:
        from .visualization import compare_models
        compare_models()
    except Exception as viz_exc:
        print(f"Comparison visualization warning: {viz_exc}")
    return summary


def run_complete_training_pipeline(model_ids=None, preprocess=False):
    from .data_preprocessor import load_master_data
    df = load_master_data(force_recompute=preprocess)
    return train_all_models(df, model_ids=model_ids)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODEL_IDS, help="Train just one model")
    parser.add_argument("--preprocess", action="store_true", help="Regenerate preprocessed master dataset")
    args = parser.parse_args()
    print(run_complete_training_pipeline([args.model] if args.model else None, preprocess=args.preprocess).to_string(index=False))


if __name__ == "__main__":
    main()

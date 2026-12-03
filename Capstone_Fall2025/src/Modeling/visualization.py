"""Model-specific figures and comparisons. All static figures use SVG."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay

from .model_config import RESULTS_DIR, MODEL_IDS, TARGET, model_dir

plt.rcParams["svg.fonttype"] = "none"


def _save_svg(path):
    path = Path(path).with_suffix(".svg")
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, format="svg", bbox_inches="tight")
    plt.close()
    return str(path)


def save_class_distribution_data(model_id, train_df, test_df):
    """Persist true split distributions so figures can be regenerated without retraining."""
    folder = model_dir(model_id)
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for split, df in (("Train", train_df), ("Test", test_df)):
        counts = df[TARGET].value_counts()
        for class_id, name in ((0, "TD"), (1, "ASD")):
            rows.append({"split": split, "class_id": class_id, "class_name": name,
                         "count": int(counts.get(class_id, 0)), "split_total": int(len(df))})
    out = folder / "class_distribution.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    return out


def create_class_distribution_plot(model_id, train_df=None, test_df=None):
    """Side-by-side train/test TD vs ASD counts; annotated count and percent per split."""
    folder = model_dir(model_id)
    path = folder / "class_distribution.csv"
    if train_df is not None and test_df is not None:
        save_class_distribution_data(model_id, train_df, test_df)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; train the model first.")
    data = pd.read_csv(path)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    x = np.arange(2)
    width = 0.34
    for offset, label, color in ((-width / 2, "TD", "#3b82b8"),
                                 (width / 2, "ASD", "#ed8a8c")):
        rows = data[data["class_name"] == label].set_index("split")
        counts = np.array([int(rows.loc[split, "count"]) for split in ("Train", "Test")])
        totals = np.array([int(rows.loc[split, "split_total"]) for split in ("Train", "Test")])
        bars = ax.bar(x + offset, counts, width, label=label, color=color)
        for bar, count, total in zip(bars, counts, totals):
            pct = 100 * count / total if total else 0
            ax.annotate(f"{count:,} ({pct:.1f}%)",
                        (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        ha="center", va="bottom", xytext=(0, 4),
                        textcoords="offset points", fontsize=9)
    ax.set_xticks(x, ["Train", "Test"])
    ax.set_ylabel("Number of samples")
    ax.set_title(f"Train and Test Class Distribution — Model {model_id}")
    ax.legend(title="Class")
    ax.set_ylim(bottom=0, top=max(1, data["count"].max() * 1.2))
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    return _save_svg(folder / "visualizations" / "train_test_class_distribution.svg")


def create_feature_importance_by_target_plot(model_id, top_k=15):
    """Two-panel plot: importances and train-set class-specific feature means."""
    folder = model_dir(model_id)
    info_path = folder / "explainability" / "explainability_analysis.json"
    if not info_path.exists():
        return None
    info = json.loads(info_path.read_text())
    top = info.get("top_features", [])[:top_k]
    if not top:
        return None
    names = [name for name, _ in top]
    importance = [float(value) for _, value in top]
    means = info.get("td_vs_asd_patterns", {})
    td = [float(means.get("TD", {}).get(name, 0)) for name in names]
    asd = [float(means.get("ASD", {}).get(name, 0)) for name in names]
    x = np.arange(len(names))
    fig, axes = plt.subplots(2, 1, figsize=(max(14, len(names) * 1.2), 11))
    axes[0].bar(x, importance, color="#669ac0")
    axes[0].set_ylabel("Feature importance")
    axes[0].set_title(f"Top Features: Importance and Target Class Comparison — Model {model_id}")
    for xi, value in zip(x, importance):
        axes[0].annotate(f"{value:.3f}", (xi, value), xytext=(0, 3),
                         textcoords="offset points", ha="center", fontsize=8)
    width = 0.36
    axes[1].bar(x - width / 2, td, width, label="TD", color="#bcdfe9")
    axes[1].bar(x + width / 2, asd, width, label="ASD", color="#f19b9e")
    axes[1].set_ylabel("Mean feature value")
    axes[1].set_title("Feature Values by Target Class (TD vs ASD) — Training Data")
    axes[1].legend()
    for ax in axes:
        ax.set_xticks(x, names, rotation=45, ha="right")
        ax.margins(y=0.15)
    fig.tight_layout()
    return _save_svg(folder / "visualizations" / "feature_importance_by_target.svg")


def create_visualizations(model_id):
    folder = model_dir(model_id)
    out = folder / "visualizations"
    out.mkdir(parents=True, exist_ok=True)
    test_path = folder / "test_predictions.csv"
    if not test_path.exists():
        raise FileNotFoundError(f"Missing test_predictions.csv for {model_id}")
    test = pd.read_csv(test_path)

    ConfusionMatrixDisplay.from_predictions(
        test[TARGET], test["predicted_td_or_asd"], labels=[0, 1],
        display_labels=["TD", "ASD"])
    plt.title(f"Confusion Matrix — {model_id}")
    _save_svg(out / "confusion_matrix.svg")

    if test[TARGET].nunique() == 2:
        RocCurveDisplay.from_predictions(test[TARGET], test["prediction_probability"])
        plt.title(f"ROC Curve — {model_id}")
        _save_svg(out / "roc_curve.svg")

    imp_path = folder / "feature_importance.json"
    if imp_path.exists():
        imp = json.loads(imp_path.read_text())
        top = sorted(imp.items(), key=lambda kv: kv[1], reverse=True)[:20]
        if top:
            names, values = zip(*top)
            plt.figure(figsize=(10, max(5, len(names) * 0.36)))
            plt.barh(list(names)[::-1], list(values)[::-1])
            plt.xlabel("Feature importance")
            plt.title(f"Feature Importance — {model_id}")
            plt.tight_layout()
            _save_svg(out / "feature_importance.svg")

    create_feature_importance_by_target_plot(model_id)
    if (folder / "class_distribution.csv").exists():
        create_class_distribution_plot(model_id)
    return str(out)


def compare_models():
    files = sorted(RESULTS_DIR.glob("model_comparison_*.csv"))
    if not files:
        raise FileNotFoundError("No saved model comparison CSV found")
    df = pd.read_csv(files[-1])
    valid = df.loc[df["status"] == "ok"].copy()
    if not valid.empty:
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar(valid["model_id"].astype(str), valid["cv_accuracy"])
        ax.set_ylabel("Cross-validation accuracy")
        ax.set_xlabel("Model ID")
        ax.set_title("Model Comparison — CV Accuracy")
        fig.tight_layout()
        _save_svg(RESULTS_DIR / "comparison_cv_accuracy.svg")
    return df


if __name__ == "__main__":
    for mid in MODEL_IDS:
        if (model_dir(mid) / "test_predictions.csv").exists():
            print(create_visualizations(mid))
    print(compare_models().to_string(index=False))

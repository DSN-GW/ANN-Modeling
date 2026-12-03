"""Global/local SHAP explanations, using the fitted model's feature order."""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
plt.rcParams["svg.fonttype"] = "none"
from .model_config import model_dir
from .xgboost_model import XGBoostClassifier


def explain_global(model_id, df, sample_size=2000, random_state=42):
    import shap
    clf = XGBoostClassifier().load_model(model_dir(model_id))
    X = df[clf.feature_names].copy()
    if len(X) > sample_size:
        X = X.sample(sample_size, random_state=random_state)
    scaled = pd.DataFrame(clf.scaler.transform(X), columns=clf.feature_names, index=X.index)
    explainer = shap.TreeExplainer(clf.booster)
    values = np.asarray(explainer.shap_values(scaled))
    if values.ndim == 3:
        values = values[:, :, 1]
    mean_abs = dict(zip(clf.feature_names, np.abs(values).mean(axis=0).astype(float).tolist()))
    folder = model_dir(model_id) / "explainability" / "shap"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "global_mean_abs.json").write_text(json.dumps(mean_abs, indent=2))
    shap.summary_plot(values, scaled, show=False)
    plt.tight_layout()
    plt.savefig(folder / "summary_beeswarm.svg", dpi=200, bbox_inches="tight")
    plt.close()
    shap.summary_plot(values, scaled, plot_type="bar", show=False)
    plt.tight_layout()
    plt.savefig(folder / "summary_bar.svg", dpi=200, bbox_inches="tight")
    plt.close()
    return mean_abs


def explain_local(model_id, df, indices=None, top_n=15):
    import shap
    clf = XGBoostClassifier().load_model(model_dir(model_id))
    X = df[clf.feature_names].reset_index(drop=True)
    if indices is None:
        indices = list(range(min(3, len(X))))
    scaled = pd.DataFrame(clf.scaler.transform(X), columns=clf.feature_names)
    explainer = shap.TreeExplainer(clf.booster)
    values = np.asarray(explainer.shap_values(scaled))
    base = np.asarray(explainer.expected_value)
    if values.ndim == 3:
        values = values[:, :, 1]
        base = base.ravel()[-1]
    else:
        base = float(base.ravel()[-1])
    folder = model_dir(model_id) / "explainability" / "shap"
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for idx in indices:
        idx = int(idx)
        explanation = shap.Explanation(values=values[idx], base_values=float(base), data=scaled.iloc[idx].values, feature_names=clf.feature_names)
        shap.plots.waterfall(explanation, max_display=top_n, show=False)
        out = folder / f"local_{idx}.svg"
        plt.savefig(out, dpi=200, bbox_inches="tight")
        plt.close()
        paths.append(str(out))
    return paths

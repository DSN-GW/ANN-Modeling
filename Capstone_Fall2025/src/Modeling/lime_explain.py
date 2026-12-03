"""Global/local LIME explanations in the original, unscaled feature space."""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
plt.rcParams["svg.fonttype"] = "none"
from .model_config import model_dir
from .xgboost_model import XGBoostClassifier


def _setup(model_id, training_df, random_state=42):
    from lime.lime_tabular import LimeTabularExplainer
    clf = XGBoostClassifier().load_model(model_dir(model_id))
    X = training_df[clf.feature_names]
    explainer = LimeTabularExplainer(X.to_numpy(dtype=float), feature_names=clf.feature_names,
                                    class_names=["TD", "ASD"], mode="classification", random_state=random_state)
    def predict_fn(array):
        frame = pd.DataFrame(array, columns=clf.feature_names)
        return clf.predict(frame)[1]
    return clf, explainer, predict_fn


def explain_global(model_id, training_df, num_explanations=100, num_features=15, random_state=42):
    clf, explainer, predict_fn = _setup(model_id, training_df, random_state)
    X = training_df[clf.feature_names]
    sampled = X.sample(min(num_explanations, len(X)), random_state=random_state)
    contributions = {f: [] for f in clf.feature_names}
    for _, row in sampled.iterrows():
        exp = explainer.explain_instance(row.to_numpy(dtype=float), predict_fn, num_features=num_features)
        for feat_id, weight in exp.as_map().get(1, []):
            contributions[clf.feature_names[feat_id]].append(abs(weight))
    mean_abs = {name: float(np.mean(vals)) if vals else 0.0 for name, vals in contributions.items()}
    folder = model_dir(model_id) / "explainability" / "lime"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "global_mean_abs.json").write_text(json.dumps(mean_abs, indent=2))
    names = sorted(mean_abs, key=mean_abs.get, reverse=True)[:20]
    plt.figure(figsize=(9, 6))
    plt.barh(names[::-1], [mean_abs[k] for k in names[::-1]])
    plt.tight_layout()
    plt.savefig(folder / "global_importance.svg", dpi=200, bbox_inches="tight")
    plt.close()
    return mean_abs


def explain_local(model_id, training_df, samples_df=None, indices=None, num_features=15):
    clf, explainer, predict_fn = _setup(model_id, training_df)
    X = (training_df if samples_df is None else samples_df)[clf.feature_names].reset_index(drop=True)
    if indices is None:
        indices = list(range(min(3, len(X))))
    folder = model_dir(model_id) / "explainability" / "lime"
    folder.mkdir(parents=True, exist_ok=True)
    outputs = []
    for idx in indices:
        idx = int(idx)
        exp = explainer.explain_instance(X.iloc[idx].to_numpy(dtype=float), predict_fn, num_features=num_features)
        html = folder / f"local_{idx}.html"
        svg = folder / f"local_{idx}.svg"
        exp.save_to_file(str(html))
        fig = exp.as_pyplot_figure()
        fig.savefig(svg, dpi=200, bbox_inches="tight")
        plt.close(fig)
        outputs.append({"index": idx, "html": str(html), "svg": str(svg)})
    return outputs

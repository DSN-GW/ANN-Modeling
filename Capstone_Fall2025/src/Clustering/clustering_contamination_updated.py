"""Consensus clustering + standardized contamination reports (V1–V8).

Status semantics: 1 = old ASD, 0 = new ASD, missing = TD.
Target semantics: td_or_asd 1 = ASD, 0 = TD.

V1/V5: Old ASD defines clusters; new ASD and TD assigned afterward.
V2/V6: Old ASD + TD define clusters; new ASD assigned afterward.
V3/V7: Old + new ASD define clusters; TD assigned afterward.
V4/V8: All participants define clusters jointly.
V1–V4: no NLP; V5–V8: NLP.

Imputation -> out-of-sample cluster assignment with a RandomForestClassifier
"""

from __future__ import annotations

import argparse
import json
import pickle
import warnings
from pathlib import Path
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["svg.fonttype"] = "none"
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from kneed import KneeLocator
from scipy.stats import f_oneway, kruskal
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from consensusclustering import ConsensusClustering
from cluster_preprocessing import fetch_final_features

try:
    import scikit_posthocs as sp
except ImportError:
    sp = None

warnings.filterwarnings("ignore", category=FutureWarning)

TARGET_COL = "td_or_asd"
LABEL_COL = "consensus_cluster"
GROUPS = ["TD", "OLD_ASD", "NEW_ASD"]
REPORT_COLS = [
    "Cluster", "TD_COUNT", "ASD_COUNT", "OLD_ASD_COUNT", "NEW_ASD_COUNT",
    "TD_PCT", "ASD_PCT", "OLD_ASD_PCT", "NEW_ASD_PCT",
]
# (description, clustering groups, projection groups, NLP enabled)
VERSION_CONFIG = {
    "V1": ("Old ASD clustering + new ASD and TD projection", ("OLD_ASD",), ("NEW_ASD", "TD"), False),
    "V2": ("Old ASD and TD clustering + new ASD projection", ("OLD_ASD", "TD"), ("NEW_ASD",), False),
    "V3": ("Old ASD and new ASD clustering + TD projection", ("OLD_ASD", "NEW_ASD"), ("TD",), False),
    "V4": ("All data clustering", ("OLD_ASD", "NEW_ASD", "TD"), (), False),
    "V5": ("Old ASD clustering + new ASD and TD projection (NLP)", ("OLD_ASD",), ("NEW_ASD", "TD"), True),
    "V6": ("Old ASD and TD clustering + new ASD projection (NLP)", ("OLD_ASD", "TD"), ("NEW_ASD",), True),
    "V7": ("Old ASD and new ASD clustering + TD projection (NLP)", ("OLD_ASD", "NEW_ASD"), ("TD",), True),
    "V8": ("All data clustering (NLP)", ("OLD_ASD", "NEW_ASD", "TD"), (), True),
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--version", nargs="+", default=["V1"], choices=[*VERSION_CONFIG, "all"])
    p.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parent.parent.parent)
    p.add_argument("--data-path", type=Path, default=None)
    p.add_argument("--k-min", type=int, default=2)
    p.add_argument("--k-max", type=int, default=6)
    p.add_argument("--iterations", type=int, default=1000)
    p.add_argument("--resample-frac", type=float, default=0.8)
    p.add_argument("--k", type=int, default=None, help="Override automatic best K (otherwise choose PAC minimum)")
    p.add_argument("--corr-thresh", type=float, default=0.7)
    p.add_argument("--text-column", default="free_response_TDprof_norm")
    p.add_argument("--embed-method", choices=["pca", "pca_umap"], default="pca")
    p.add_argument("--pca-var", type=float, default=0.95)
    p.add_argument("--umap-n-neighbors", type=int, default=20)
    p.add_argument("--umap-min-dist", type=float, default=0.1)
    p.add_argument("--umap-components", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-significance", action="store_true")
    return p.parse_args()


def load_data(data_path: Path) -> pd.DataFrame:
    raw = pd.read_csv(data_path)
    required = {"sub", "status", TARGET_COL}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"Missing required raw columns: {sorted(missing)}")
    if raw["sub"].isna().any() or raw["sub"].duplicated().any():
        raise ValueError("'sub' must be present and unique per participant to preserve group labels")

    # Normalize common representations, including strings 'NA' / 'nan'.
    status = pd.to_numeric(raw["status"].replace(r"^\s*(NA|N/A|nan|none|)\s*$", np.nan, regex=True), errors="raise")
    target = pd.to_numeric(raw[TARGET_COL], errors="raise")
    if not target.isin([0, 1]).all():
        raise ValueError("td_or_asd must contain only 0 (TD) or 1 (ASD)")
    if not status.dropna().isin([0, 1]).all():
        raise ValueError("status must be 0 (new ASD), 1 (old ASD), or missing (TD)")
    if ((target == 0) & status.notna()).any() or ((target == 1) & status.isna()).any():
        raise ValueError("Inconsistent status/td_or_asd: TD must have missing status; ASD must have 0 or 1")

    raw[TARGET_COL] = target.astype(int)
    raw["participant_group"] = np.select(
        [status.eq(1), status.eq(0), target.eq(0)],
        ["OLD_ASD", "NEW_ASD", "TD"], default="UNKNOWN"
    )
    return raw


def generate_contamination_report(labeled: pd.DataFrame) -> pd.DataFrame:
    """Count rows assigned to each cluster, denominator = size of that cluster.

    Both ASD_COUNT and its OLD/NEW components are reported; ASD_PCT = OLD_ASD_PCT
    + NEW_ASD_PCT up to rounding. TD_PCT + ASD_PCT = 100 for nonempty clusters.
    """
    if labeled.empty:
        return pd.DataFrame(columns=REPORT_COLS)
    if labeled[[LABEL_COL, "participant_group"]].isna().any().any():
        raise ValueError("Cannot report: cluster or participant_group is missing")
    invalid = set(labeled["participant_group"].unique()) - set(GROUPS)
    if invalid:
        raise ValueError(f"Unexpected participant group(s): {invalid}")
    counts = pd.crosstab(labeled[LABEL_COL], labeled["participant_group"]).reindex(columns=GROUPS, fill_value=0)
    report = pd.DataFrame(index=counts.index)
    for group in GROUPS:
        report[f"{group}_COUNT"] = counts[group].astype(int)
    report["ASD_COUNT"] = report["OLD_ASD_COUNT"] + report["NEW_ASD_COUNT"]
    total = report["TD_COUNT"] + report["ASD_COUNT"]
    for group in ["TD", "ASD", "OLD_ASD", "NEW_ASD"]:
        report[f"{group}_PCT"] = (100 * report[f"{group}_COUNT"] / total).round(2)
    report.index.name = "Cluster"
    return report.reset_index().sort_values("Cluster")[REPORT_COLS]


def embed_data(x_scaled: np.ndarray, args):
    pca_full = PCA().fit(x_scaled)
    n = int(np.searchsorted(np.cumsum(pca_full.explained_variance_ratio_), args.pca_var) + 1)
    pca = PCA(n_components=n, random_state=args.seed).fit(x_scaled)
    x_pca = pca.transform(x_scaled)
    if args.embed_method == "pca":
        return x_pca, pca, None
    from umap.umap_ import UMAP
    n_components = min(args.umap_components, x_pca.shape[1])
    umap = UMAP(
        n_neighbors=min(args.umap_n_neighbors, len(x_pca) - 1),
        min_dist=args.umap_min_dist, n_components=n_components,
        metric="euclidean", random_state=args.seed,
    ).fit(x_pca)
    return umap.transform(x_pca), pca, umap


def transform_other(df: pd.DataFrame, features, scaler, pca, umap):
    x = pca.transform(scaler.transform(df[features].to_numpy()))
    return umap.transform(x) if umap is not None else x


def consensus_clusterer(matrix: np.ndarray, k: int) -> np.ndarray:
    return AgglomerativeClustering(
        n_clusters=k, metric="precomputed", linkage="average"
    ).fit_predict(1 - matrix)


def compute_pac(matrix, lower=0.1, upper=0.9):
    vals = matrix[np.triu_indices_from(matrix, k=1)]
    if len(vals) == 0:
        return float("nan")
    return float(np.mean((vals > lower) & (vals < upper)))


def cluster_stability(matrix, labels):
    within = []
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        if len(idx) <= 1:
            continue
        sub = matrix[np.ix_(idx, idx)]
        within.append((len(idx), float(np.mean(sub[np.triu_indices(len(idx), 1)]))))
    return float(np.average([v for _, v in within], weights=[w for w, _ in within])) if within else float("nan")


def select_best_k(metrics: pd.DataFrame, override_k: int | None):
    # PAC-minimum is the  selection rule. Can be changed to MaxStability
    if override_k is not None:
        if override_k not in metrics["K"].values:
            raise ValueError(f"Chosen k={override_k} not in allowed range {metrics.K.tolist()}")
        return override_k
    # return int(metrics.loc[metrics["PAC"].idxmin(), "K"])
    return int(metrics.loc[metrics["WITHIN_CLUSTER_STABILITY"].idxmax(), "K"])


def plot_metric(metrics, col, outdir, ylabel):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(metrics["K"], metrics[col], marker="o")
    ax.set(xlabel="K", ylabel=ylabel, title=f"{ylabel} vs K")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(outdir / f"{col.lower()}_vs_k.svg", format="svg", bbox_inches="tight")
    plt.close(fig)


def save_table_svg(frame: pd.DataFrame, path: Path, title: str):
    printable = frame.copy()
    for c in printable.select_dtypes(include="number").columns:
        if c.endswith("_PCT"):
            printable[c] = printable[c].map(lambda v: f"{v:.2f}")
    width = max(12, 1.5 * len(printable.columns))
    height = max(2.3, 1.1 + 0.38 * len(printable))
    fig, ax = plt.subplots(figsize=(width, height))
    ax.axis("off")
    ax.set_title(title, fontsize=13, fontweight="bold", pad=16)
    tab = ax.table(cellText=printable.values, colLabels=printable.columns, loc="center", cellLoc="center")
    tab.auto_set_font_size(False)
    tab.set_fontsize(9)
    tab.scale(1, 1.35)
    fig.savefig(path, format="svg", bbox_inches="tight")
    plt.close(fig)


def plot_pca_loadings(pca, features, outdir, top_n=10):
    for i, component in enumerate(pca.components_[:5], 1):
        ids = np.argsort(np.abs(component))[-top_n:]
        fig, ax = plt.subplots(figsize=(11, 4))
        ax.bar(np.array(features)[ids], component[ids])
        ax.tick_params(axis="x", rotation=45)
        ax.set_title(f"PC{i} loadings")
        fig.tight_layout()
        fig.savefig(outdir / f"PC{i}_loadings.svg", format="svg", bbox_inches="tight")
        plt.close(fig)


def save_profiles_and_significance(labeled, features, outdir, skip_significance=False):
    profile_dir = outdir / "cluster_profiles"
    profile_dir.mkdir(exist_ok=True)
    summary = []
    for feature in features:
        profiles = labeled.groupby(LABEL_COL)[feature].agg(["count", "mean", "std", "median"])
        profiles.to_csv(profile_dir / f"profile_{feature}.csv")
        if skip_significance:
            continue
        samples = [g[feature].dropna().to_numpy() for _, g in labeled.groupby(LABEL_COL)]
        try:
            f_stat, p_anova = f_oneway(*samples)
        except ValueError:
            f_stat, p_anova = np.nan, np.nan
        try:
            h_stat, p_kruskal = kruskal(*samples)
        except ValueError:
            h_stat, p_kruskal = np.nan, np.nan
        summary.append({"feature": feature, "anova_F": f_stat, "anova_p": p_anova,
                        "kruskal_H": h_stat, "kruskal_p": p_kruskal})
        if sp is not None:
            try:
                sp.posthoc_dunn(labeled, val_col=feature, group_col=LABEL_COL, p_adjust="bonferroni").to_csv(
                    profile_dir / f"dunn_{feature}.csv")
            except ValueError:
                pass
    if summary:
        pd.DataFrame(summary).to_csv(outdir / "significance_tests.csv", index=False)


def run_version(raw: pd.DataFrame, version: str, args, results_root: Path):
    description, train_groups, projection_groups, use_nlp = VERSION_CONFIG[version]
    outdir = results_root / version
    plots_dir = outdir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== {version}: {description} ===", flush=True)

    # Engineer features for training and out-of-sample groups together.
    # Only train_groups enter the scaler, PCA and consensus clustering fit.
    selected_groups = set(train_groups) | set(projection_groups)
    subset = raw.loc[raw["participant_group"].isin(selected_groups)].copy()
    if subset.empty:
        raise ValueError(f"No participants available for {version}")
    metadata = subset[["sub", TARGET_COL, "participant_group"]].copy()
    features_input = subset.drop(columns=["status", "participant_group", "Unnamed: 0"], errors="ignore")
    _, _, high_corr_features, vif_df_final, features, processed = fetch_final_features(
        data=features_input, text_col=args.text_column,
        thresh=args.corr_thresh, plot_path=plots_dir, Use_nlp=use_nlp,
    )
    features = list(features)
    if "sub" not in processed.columns:
        raise ValueError("fetch_final_features must retain the participant identifier 'sub'")
    if processed["sub"].duplicated().any():
        raise ValueError("Preprocessing produced duplicated participant IDs")
    # Don't merge the classification target twice; use the original metadata.
    processed = processed.drop(columns=[TARGET_COL, "participant_group", "status"], errors="ignore")
    df = processed.merge(metadata, on="sub", how="left", validate="one_to_one")
    if df["participant_group"].isna().any():
        raise ValueError("Preprocessing produced participant IDs not in the selected original data")
    if not features or not set(features).issubset(df.columns):
        raise ValueError("No usable selected features returned by preprocessing")
    if df[features].isna().any().any():
        raise ValueError("Selected features contain NaNs after preprocessing")

    train = df[df["participant_group"].isin(train_groups)].copy().reset_index(drop=True)
    projected = df[df["participant_group"].isin(projection_groups)].copy().reset_index(drop=True)
    if len(train) <= args.k_min or len(train) < args.k_max:
        raise ValueError(f"{version} has only {len(train)} training rows; reduce --k-max {args.k_max}")

    scaler = StandardScaler().fit(train[features].to_numpy())
    x_scaled = scaler.transform(train[features].to_numpy())
    x_embed, pca, umap = embed_data(x_scaled, args)
    for name, obj in [("scaler.pkl", scaler), ("pca_model.pkl", pca), ("umap_model.pkl", umap)]:
        if obj is not None:
            with (outdir / name).open("wb") as f:
                pickle.dump(obj, f)
    plot_pca_loadings(pca, features, plots_dir)

    cc = ConsensusClustering(
        clustering_obj=KMeans(n_init=10, random_state=args.seed),
        min_clusters=args.k_min, max_clusters=args.k_max,
        n_resamples=args.iterations, resample_frac=args.resample_frac,
        k_param="n_clusters", rng=args.seed,
    )
    cc.fit(x_embed, progress_bar=True, n_jobs=-1)
    matrices = {}
    metric_rows = []
    for k in cc.cluster_range_:
        k = int(k)
        matrix = cc.consensus_k(k)
        matrices[k] = matrix
        labels = consensus_clusterer(matrix, k)
        metric_rows.append({"K": k, "PAC": compute_pac(matrix),
                            "CDF_AUC": float(cc.area_under_cdf(k)),
                            "AVG_CONSENSUS": float(np.mean(matrix)),
                            "WITHIN_CLUSTER_STABILITY": cluster_stability(matrix, labels)})
    metrics = pd.DataFrame(metric_rows).sort_values("K")
    metrics.to_csv(outdir / "k_metrics.csv", index=False)
    for column, title in [("PAC", "PAC (lower is better)"),
                          ("CDF_AUC", "Consensus CDF AUC"),
                          ("WITHIN_CLUSTER_STABILITY", "Within-cluster stability")]:
        plot_metric(metrics, column, plots_dir, title)

    best_k = select_best_k(metrics, args.k)
    labels = consensus_clusterer(matrices[best_k], best_k)
    train[LABEL_COL] = labels
    distance = 1 - matrices[best_k]
    np.fill_diagonal(distance, 0.0)
    silhouette = float(silhouette_score(distance, labels, metric="precomputed"))
    print(f"Selected K={best_k}; silhouette={silhouette:.3f}")

    train.to_csv(outdir / "consensus_labeled.csv", index=False)
    # Keep compatibility with original output filenames.
    if projection_groups:
        train.to_csv(outdir / "asd_consensus_labeled.csv", index=False)
    else:
        train.to_csv(outdir / "asd_and_td_consensus.csv", index=False)
    save_profiles_and_significance(train, features, outdir, args.skip_significance)

    if not projected.empty:
        clf = RandomForestClassifier(n_estimators=400, bootstrap=True, random_state=args.seed)
        clf.fit(x_embed, labels)
        projected[LABEL_COL] = clf.predict(transform_other(projected, features, scaler, pca, umap))
        projected["consensus_cluster_pred"] = projected[LABEL_COL]
        for group in projection_groups:
            group_df = projected[projected["participant_group"] == group]
            group_df.to_csv(outdir / f"{group.lower()}_projected_to_consensus.csv", index=False)
            if group == "TD":
                group_df.to_csv(outdir / "td_projected_to_consensus.csv", index=False)
        with (outdir / "projection_classifier.pkl").open("wb") as f:
            pickle.dump(clf, f)
        labeled = pd.concat([train, projected], ignore_index=True)
    else:
        labeled = train

    labeled.to_csv(outdir / "all_assigned_participants.csv", index=False)
    report = generate_contamination_report(labeled)
    report.to_csv(outdir / "contamination_report.csv", index=False)
    save_table_svg(report, outdir / "contamination_report.svg", f"{version} — {description}")
    print(report.to_string(index=False))

    info = {
        "version": version, "description": description,
        "training_groups": list(train_groups), "projection_groups": list(projection_groups),
        "use_nlp": use_nlp, "selected_k": best_k, "silhouette": silhouette,
        "features": features,
        "high_correlation_features": list(high_corr_features),
        "n_train": len(train),
        "n_projected": len(projected),
        "n_projected_by_group": projected["participant_group"].value_counts().to_dict(),
        "n_reported": len(labeled),
        "k_min": args.k_min, "k_max": args.k_max,
        "iterations": args.iterations, "resample_fraction": args.resample_frac,
    }
    with (outdir / "info.json").open("w") as f:
        json.dump(info, f, indent=2, default=lambda obj: obj.item() if isinstance(obj, np.generic) else str(obj))
    return report.assign(Version=version)[["Version", *REPORT_COLS]]


def main():
    args = parse_args()
    if not 0 < args.pca_var <= 1:
        raise ValueError("--pca-var must be in (0, 1]")
    project_root = args.project_root.resolve()
    data_path = args.data_path or project_root / "data" / "Data_Clustering" / "LLM_data_aggregate_all_participants.csv"
    results_root = project_root / "Results" / "Clustering"
    results_root.mkdir(parents=True, exist_ok=True)
    raw = load_data(data_path)
    print("Original participant counts:")
    print(raw["participant_group"].value_counts().to_string())
    selected_versions = list(VERSION_CONFIG) if "all" in args.version else list(dict.fromkeys(args.version))
    reports = [run_version(raw, v, args, results_root) for v in selected_versions]
    final = pd.concat(reports, ignore_index=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"all_versions_contamination_report_{timestamp}.csv"

    final.to_csv(results_root / filename, index=False)
    print(f"\nSaved combined results: {results_root / filename}")


if __name__ == "__main__":
    main()


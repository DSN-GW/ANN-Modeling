"""Compare participant-level cluster assignments across any subset of V1...V8.

Uses Results/Clustering/V*/all_assigned_participants.csv from the existing
clustering_contamination_updated.py pipeline. Does NOT re-run clustering.

Example:
    python compare_clusters.py --versions V1 V2 V3 V4
    python compare_clusters.py --versions V1 V2 V3 V4 --reference V1
    python compare_clusters.py --versions all --results-root "C:/path/to/Capstone_Fall2025/Results/Clustering"

Outputs CSV summaries, SVG heatmaps, and a static SVG alluvial/Sankey diagram.
"""
from __future__ import annotations

import argparse
from datetime import datetime
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as MplPath
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

VERSION_NAMES = [f"V{i}" for i in range(1, 9)]
ID_COL = "sub"
CLUSTER_COL = "consensus_cluster"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--versions", nargs="+", default=["V1", "V2", "V3", "V4"],
                   choices=[*VERSION_NAMES, "all"], help="Versions to compare in display order")
    p.add_argument("--reference", default=None, choices=VERSION_NAMES,
                   help="Reference version for best-match mapping (default: first selected)")
    p.add_argument("--results-root", type=Path, default=None,
                   help="Results/Clustering directory; autodetected if omitted")
    p.add_argument("--min-match-pct", type=float, default=15.0,
                   help="Minimum %% of reference cluster for substantial secondary matches")
    return p.parse_args()


def find_results_root(explicit: Path | None) -> Path:
    if explicit is not None:
        root = explicit.expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"Results directory does not exist: {root}")
        return root
    search_starts = [Path.cwd(), Path(__file__).resolve().parent]
    for start in search_starts:
        for parent in [start, *start.parents]:
            candidate = parent / "Results" / "Clustering"
            if candidate.is_dir():
                return candidate
    raise FileNotFoundError(
        "Could not locate Results/Clustering. Pass --results-root with its full path."
    )


def load_assignments(root: Path, versions: list[str]) -> dict[str, pd.Series]:
    output = {}
    for version in versions:
        file = root / version / "all_assigned_participants.csv"
        if not file.exists():
            raise FileNotFoundError(
                f"Missing {file}. Run the clustering script for {version} first."
            )
        df = pd.read_csv(file, dtype={ID_COL: str})
        missing = {ID_COL, CLUSTER_COL} - set(df.columns)
        if missing:
            raise ValueError(f"{file}: missing required columns: {sorted(missing)}")
        if df[ID_COL].isna().any() or df[ID_COL].duplicated().any():
            raise ValueError(f"{file}: participant IDs must be unique and non-null")
        if df[CLUSTER_COL].isna().any():
            raise ValueError(f"{file}: found missing cluster labels")
        output[version] = df.set_index(ID_COL)[CLUSTER_COL].rename(version)
        print(f"{version}: {len(df)} assigned participants, {df[CLUSTER_COL].nunique()} clusters")
    return output


def natural_order(values) -> list:
    """Sort numeric clusters numerically and strings alphabetically."""
    values = list(values)
    try:
        return sorted(values, key=lambda v: float(v))
    except (ValueError, TypeError):
        return sorted(values, key=str)


def overlap_metrics(pair: pd.DataFrame, a: str, b: str):
    counts = pd.crosstab(pair[a], pair[b]).reindex(
        index=natural_order(pair[a].unique()),
        columns=natural_order(pair[b].unique()), fill_value=0,
    )
    row_sizes = counts.sum(axis=1)
    col_sizes = counts.sum(axis=0)
    jaccard = counts.div(
        counts.to_numpy() * 0 + row_sizes.to_numpy()[:, None]
        + col_sizes.to_numpy()[None, :] - counts.to_numpy()
    ).fillna(0)
    reference_pct = counts.div(row_sizes, axis=0).mul(100).fillna(0)
    target_pct = counts.div(col_sizes, axis=1).mul(100).fillna(0)
    return counts, jaccard, reference_pct, target_pct


def save_heatmap(data: pd.DataFrame, filename: Path, title: str,
                 colorbar_label: str, fmt: str):
    fig_w = max(6.5, 1.1 * len(data.columns) + 2.7)
    fig_h = max(4.6, .82 * len(data.index) + 2)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    matrix = data.to_numpy(dtype=float)
    im = ax.imshow(matrix, cmap="Blues", aspect="auto", vmin=0,
                   vmax=(100 if fmt == "percent" else 1 if fmt == "jaccard" else None))
    ax.set_xticks(np.arange(len(data.columns)), [str(x) for x in data.columns])
    ax.set_yticks(np.arange(len(data.index)), [str(x) for x in data.index])
    ax.set_xlabel("Target cluster")
    ax.set_ylabel("Reference cluster")
    ax.set_title(title)
    threshold = (matrix.max() if matrix.size else 0) * 0.5
    for i in range(len(data.index)):
        for j in range(len(data.columns)):
            val = matrix[i, j]
            displayed = f"{val:.1f}%" if fmt == "percent" else (f"{val:.2f}" if fmt == "jaccard" else str(int(val)))
            ax.text(j, i, displayed, ha="center", va="center", fontsize=9,
                    color="white" if val > threshold else "black")
    cb = fig.colorbar(im, ax=ax)
    cb.set_label(colorbar_label)
    fig.tight_layout()
    fig.savefig(filename, format="svg", bbox_inches="tight")
    plt.close(fig)


def pairwise_comparisons(assignments: dict, versions: list[str], out: Path) -> pd.DataFrame:
    rows = []
    for a, b in combinations(versions, 2):
        pair = pd.concat([assignments[a], assignments[b]], axis=1, join="inner").dropna()
        if len(pair) < 2:
            raise ValueError(f"{a} vs {b}: insufficient common participants ({len(pair)})")
        counts, jac, ref_pct, target_pct = overlap_metrics(pair, a, b)
        stem = f"{a}_vs_{b}"
        counts.to_csv(out / f"{stem}_overlap_counts.csv")
        jac.round(5).to_csv(out / f"{stem}_jaccard.csv")
        ref_pct.round(2).to_csv(out / f"{stem}_reference_overlap_pct.csv")
        target_pct.round(2).to_csv(out / f"{stem}_target_overlap_pct.csv")
        save_heatmap(counts, out / f"{stem}_overlap_counts.svg",
                     f"{a} → {b} | Shared participant counts (n={len(pair)})", "Participants", "count")
        save_heatmap(jac, out / f"{stem}_jaccard.svg",
                     f"{a} → {b} | Jaccard similarity", "Jaccard", "jaccard")
        save_heatmap(ref_pct, out / f"{stem}_reference_overlap_pct.svg",
                     f"{a} → {b} | % of each {a} cluster", "% of reference cluster", "percent")
        rows.append({"Version_A": a, "Version_B": b, "Common_participants": len(pair),
                     "Clusters_A": counts.shape[0], "Clusters_B": counts.shape[1],
                     "ARI": adjusted_rand_score(pair[a], pair[b]),
                     "NMI": normalized_mutual_info_score(pair[a], pair[b])})
    result = pd.DataFrame(rows)
    result.round(4).to_csv(out / "pairwise_ARI_NMI.csv", index=False)
    return result


def align_to_reference(assignments: dict, versions: list[str], reference: str,
                       out: Path, min_match_pct: float):
    """Report EVERY reference cluster's best Jaccard match; also all substantive alternatives.

    Best matches are not one-to-one. Also save an optional Hungarian mapping,
    which is one-to-one and can leave clusters unmatched when K differs.
    """
    detailed_rows, best_rows, hungarian_rows = [], [], []
    for target in versions:
        if target == reference:
            continue
        pair = pd.concat([assignments[reference], assignments[target]], axis=1,
                         join="inner").dropna()
        counts, jac, ref_pct, target_pct = overlap_metrics(pair, reference, target)
        for ref_cluster in counts.index:
            options = sorted(counts.columns,
                             key=lambda c: (-jac.loc[ref_cluster, c], -counts.loc[ref_cluster, c], str(c)))
            for rank, target_cluster in enumerate(options, start=1):
                n = int(counts.loc[ref_cluster, target_cluster])
                if n == 0:
                    continue
                detailed_rows.append({
                    "Reference_version": reference, "Reference_cluster": ref_cluster,
                    "Target_version": target, "Target_cluster": target_cluster,
                    "Rank_by_Jaccard": rank, "Overlap_count": n,
                    "Reference_cluster_size": int(counts.loc[ref_cluster].sum()),
                    "Target_cluster_size": int(counts[target_cluster].sum()),
                    "Reference_overlap_pct": round(ref_pct.loc[ref_cluster, target_cluster], 2),
                    "Target_overlap_pct": round(target_pct.loc[ref_cluster, target_cluster], 2),
                    "Jaccard": round(jac.loc[ref_cluster, target_cluster], 4),
                    "Substantial_overlap": bool(ref_pct.loc[ref_cluster, target_cluster] >= min_match_pct),
                })
            winner = options[0]
            best_rows.append({
                "Reference_cluster": f"{reference}C{ref_cluster}",
                "Version": target, "Best_match": f"{target}C{winner}",
                "Overlap_count": int(counts.loc[ref_cluster, winner]),
                "Reference_overlap_pct": round(ref_pct.loc[ref_cluster, winner], 2),
                "Jaccard": round(jac.loc[ref_cluster, winner], 4),
            })
        ii, jj = linear_sum_assignment(-jac.to_numpy())
        for i, j in zip(ii, jj):
            hungarian_rows.append({"Reference_cluster": f"{reference}C{counts.index[i]}",
                                   "Target_cluster": f"{target}C{counts.columns[j]}",
                                   "Jaccard": round(jac.iloc[i, j], 4),
                                   "Reference_overlap_pct": round(ref_pct.iloc[i, j], 2)})
    detailed = pd.DataFrame(detailed_rows)
    detailed.to_csv(out / "all_reference_matches.csv", index=False)
    detailed.loc[detailed["Substantial_overlap"]].to_csv(
        out / "substantial_reference_matches.csv", index=False)
    best = pd.DataFrame(best_rows)
    best.to_csv(out / "reference_best_matches_long.csv", index=False)
    wide = best.pivot(index="Reference_cluster", columns="Version", values="Best_match")
    wide = wide.reindex(columns=[v for v in versions if v != reference])
    wide.reset_index().to_csv(out / "reference_cluster_alignment.csv", index=False)
    pd.DataFrame(hungarian_rows).to_csv(out / "optional_one_to_one_Hungarian_mapping.csv", index=False)
    return wide, detailed


def _ribbon(ax, x0, x1, y0, y1, z0, z1, color, alpha=0.57):
    """Cubic ribbons between vertically stacked strata (matplotlib → real vector SVG)."""
    midpoint_0 = x0 + 0.47 * (x1 - x0)
    midpoint_1 = x1 - 0.47 * (x1 - x0)
    verts = [
        (x0, y0), (midpoint_0, y0), (midpoint_1, z0), (x1, z0),
        (x1, z1), (midpoint_1, z1), (midpoint_0, y1), (x0, y1), (x0, y0)
    ]
    codes = [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
             MplPath.LINETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
             MplPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MplPath(verts, codes), facecolor=color,
                           edgecolor="none", alpha=alpha, zorder=1))


def save_alluvial(common: pd.DataFrame, versions: list[str], path: Path):
    """Alluvial diagram of participants present in ALL selected versions.

    Every adjacent pair uses the same global intersection so flow widths
    remain consistent across the full diagram.
    """
    if common.empty or len(versions) < 2:
        return
    n = len(common)
    clusters = {v: natural_order(common[v].unique()) for v in versions}
    counts = {v: common[v].value_counts() for v in versions}
    gap = max(n * .012, 1.0)
    top_pad = max(n * .04, 5)
    max_height = max(n + gap * (len(cs) - 1) for cs in clusters.values()) + top_pad * 2
    positions = {}
    for v in versions:
        y = top_pad + (max_height - 2 * top_pad - n - gap * (len(clusters[v]) - 1)) / 2
        for c in clusters[v]:
            ct = int(counts[v][c])
            positions[(v, c)] = (y, y + ct)
            y += ct + gap
    fig, ax = plt.subplots(figsize=(max(12, len(versions) * 4.4), 9))
    cmap = plt.get_cmap("tab20")
    palette = {(v, c): cmap(i % 20)
               for v in versions for i, c in enumerate(clusters[v])}
    xs = np.linspace(0, 1, len(versions))
    bar_width = .012
    for i in range(len(versions) - 1):
        a, b = versions[i], versions[i+1]
        pairs = pd.crosstab(common[a], common[b]).reindex(
            index=clusters[a], columns=clusters[b], fill_value=0)
        source_cursor = {c: positions[(a, c)][0] for c in clusters[a]}
        dest_cursor = {c: positions[(b, c)][0] for c in clusters[b]}
        for ca in clusters[a]:
            for cb in clusters[b]:
                amount = int(pairs.loc[ca, cb])
                if amount == 0:
                    continue
                y0 = source_cursor[ca]
                z0 = dest_cursor[cb]
                _ribbon(ax, xs[i]+bar_width/2, xs[i+1]-bar_width/2,
                        y0, y0+amount, z0, z0+amount, palette[(a, ca)])
                source_cursor[ca] += amount
                dest_cursor[cb] += amount
    for i, v in enumerate(versions):
        for c in clusters[v]:
            y0, y1 = positions[(v, c)]
            ax.add_patch(Rectangle((xs[i]-bar_width/2, y0), bar_width,
                                   y1-y0, facecolor=palette[(v,c)],
                                   edgecolor="white", linewidth=.5, zorder=4))
            label = f"{v}C{c} (n={int(counts[v][c])})"
            if i == len(versions) - 1:
                ax.text(xs[i] + .017, (y0+y1)/2, label,
                        ha="left", va="center", fontsize=9)
            else:
                ax.text(xs[i] - .017, (y0+y1)/2, label,
                        ha="right", va="center", fontsize=9)
    ax.set_xlim(-.22, 1.22)
    ax.set_ylim(max_height, 0)
    ax.set_xticks(xs, versions, fontsize=12, fontweight="bold")
    ax.tick_params(axis="x", bottom=False, top=True, labelbottom=False, labeltop=True, pad=12)
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(f"Cross-version participant flows | {n} common participants\n"
                 "Ribbon thickness = number of participants; cluster IDs are version-specific",
                 fontsize=14, pad=36)
    fig.tight_layout()
    fig.savefig(path, format="svg", bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()
    versions = VERSION_NAMES if "all" in args.versions else list(dict.fromkeys(args.versions))
    if len(versions) < 2:
        raise ValueError("Select at least two versions to compare")
    reference = args.reference or versions[0]
    if reference not in versions:
        raise ValueError(f"Reference {reference} is not in selected versions {versions}")
    root = find_results_root(args.results_root)
    out = root / f"CrossVersionComparison_{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True)
    print(f"Reading cluster assignments from {root}")
    assignments = load_assignments(root, versions)
    common = pd.concat([assignments[v] for v in versions], axis=1, join="inner").dropna()
    if len(common) < 2:
        raise ValueError("Less than two participants are present in every selected version")
    print(f"Participants present in ALL versions: {len(common)}")
    common.to_csv(out / "common_participant_assignments.csv", index_label=ID_COL)
    print("Calculating pairwise similarity (each pair uses its own common participants)...")
    overall = pairwise_comparisons(assignments, versions, out)
    print(overall.round(3).to_string(index=False))
    print(f"Aligning all other versions against {reference}...")
    alignment, _ = align_to_reference(assignments, versions, reference,
                                      out, args.min_match_pct)
    print(alignment.to_string())
    print("Drawing alluvial/Sankey flow diagram (global common participants)...")
    save_alluvial(common, versions, out / "cluster_flows.svg")
    print(f"\nSaved comparison reports and SVGs in:\n{out}")
    print("NOTE: best matches use Jaccard and are not forced to be one-to-one.")
    print("Pairwise comparisons use pairwise common IDs; flow uses IDs common to ALL versions.")


if __name__ == "__main__":
    main()

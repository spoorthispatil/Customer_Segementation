"""
visualise.py
────────────
All chart functions for the project.

Every function returns a matplotlib Figure so callers can
either .savefig() or .show() as needed.

Usage
-----
    from src.visualise import (
        plot_skewness_comparison, plot_elbow_and_silhouette,
        plot_cluster_metrics, plot_3d_rfm, plot_radar,
        plot_revenue_bars, plot_pca_scatter
    )
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

from src.config import CLUSTER_COLORS, CLUSTER_LABELS, FIGURE_DPI


# ── Theme ──────────────────────────────────────────────────────────────────

plt.rcParams.update(
    {
        "figure.dpi": FIGURE_DPI,
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
    }
)

_PALETTE = list(CLUSTER_COLORS.values())


# ── Public chart functions ─────────────────────────────────────────────────

def plot_skewness_comparison(rfm: pd.DataFrame) -> plt.Figure:
    """
    Before / after skewness bar chart for all three RFM features.
    """
    features = ["Recency", "Frequency", "Monetary"]
    before = [rfm[f].skew() for f in features]
    after = [rfm[f"{f}_log"].skew() for f in features]

    x = np.arange(len(features))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 4))
    b1 = ax.bar(x - width / 2, before, width, label="Before log1p", color="#e15759", alpha=0.85)
    b2 = ax.bar(x + width / 2, after, width, label="After log1p", color="#4e79a7", alpha=0.85)

    ax.axhline(0, color="grey", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(features)
    ax.set_ylabel("Skewness")
    ax.set_title("RFM Feature Skewness — Before and After log1p Transform")
    ax.legend()

    for bar in b1:
        ax.annotate(
            f"{bar.get_height():.1f}",
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8,
        )
    for bar in b2:
        yval = bar.get_height()
        ax.annotate(
            f"{yval:.2f}",
            xy=(bar.get_x() + bar.get_width() / 2, yval),
            xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8,
        )
    fig.tight_layout()
    return fig


def plot_elbow_and_silhouette(metrics_df: pd.DataFrame) -> plt.Figure:
    """
    Side-by-side Elbow + Silhouette Score plots with K=4 annotated.
    """
    k = metrics_df.index.values

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Elbow
    ax = axes[0]
    ax.plot(k, metrics_df["inertia"], marker="o", color="#4e79a7", linewidth=2)
    ax.axvline(4, color="#e15759", linestyle="--", linewidth=1.5, label="K = 4 selected")
    ax.set_xlabel("Number of Clusters (K)")
    ax.set_ylabel("WCSS (Inertia)")
    ax.set_title("Elbow Method")
    ax.legend(fontsize=9)

    # Silhouette
    ax = axes[1]
    ax.plot(k, metrics_df["silhouette"], marker="s", color="#59a14f", linewidth=2)
    ax.axvline(4, color="#e15759", linestyle="--", linewidth=1.5, label="K = 4 selected")
    ax.set_xlabel("Number of Clusters (K)")
    ax.set_ylabel("Silhouette Score")
    ax.set_title("Silhouette Score per K")
    ax.legend(fontsize=9)

    fig.suptitle(
        "Cluster Selection: Elbow + Silhouette (K = 4 balances inertia drop and interpretability)",
        fontsize=11, y=1.02,
    )
    fig.tight_layout()
    return fig


def plot_cluster_metrics_table(metrics_df: pd.DataFrame) -> plt.Figure:
    """
    Three-metric comparison table (Silhouette, DB, CH) as a colour-coded plot.
    """
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    titles = ["Silhouette ↑ higher better", "Davies-Bouldin ↓ lower better", "Calinski-Harabasz ↑ higher better"]
    cols = ["silhouette", "davies_bouldin", "calinski_harabasz"]
    colors = ["#4e79a7", "#e15759", "#59a14f"]

    for ax, col, title, color in zip(axes, cols, titles, colors):
        ax.plot(metrics_df.index, metrics_df[col], marker="o", color=color, linewidth=2)
        ax.axvline(4, color="grey", linestyle="--", linewidth=1.2, label="K=4")
        ax.set_xlabel("K")
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=8)

    fig.suptitle("Three-Metric Cluster Evaluation", fontsize=12)
    fig.tight_layout()
    return fig


def plot_algorithm_comparison(compare_df: pd.DataFrame) -> plt.Figure:
    """
    Grouped bar chart comparing K-Means vs Agglomerative on Silhouette and DB score.
    """
    # Filter to numeric rows only
    num_df = compare_df[pd.to_numeric(compare_df["Silhouette"], errors="coerce").notna()].copy()
    num_df["Silhouette"] = num_df["Silhouette"].astype(float)
    num_df["Davies-Bouldin"] = num_df["Davies-Bouldin"].astype(float)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    colors = ["#4e79a7", "#f28e2b"]
    for ax, col, title in zip(
        axes,
        ["Silhouette", "Davies-Bouldin"],
        ["Silhouette Score (↑ better)", "Davies-Bouldin Index (↓ better)"],
    ):
        ax.bar(num_df.index, num_df[col], color=colors[: len(num_df)], alpha=0.85)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("Score")
        for i, v in enumerate(num_df[col]):
            ax.text(i, v + 0.005, f"{v:.3f}", ha="center", fontsize=9)

    fig.suptitle(
        "Algorithm Comparison — K-Means outperforms Agglomerative on this RFM data",
        fontsize=11,
    )
    # Add DBSCAN note
    fig.text(0.5, -0.04,
             "DBSCAN (eps=0.5): collapsed to 1 cluster — unsuitable for this data density.",
             ha="center", fontsize=9, color="grey")
    fig.tight_layout()
    return fig


def plot_pca_scatter(rfm: pd.DataFrame, X: np.ndarray) -> plt.Figure:
    """
    2D PCA scatter coloured by cluster with cluster centroids labelled.
    """
    from sklearn.decomposition import PCA

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X)

    fig, ax = plt.subplots(figsize=(9, 6))
    for c in sorted(rfm["Cluster"].unique()):
        mask = rfm["Cluster"] == c
        ax.scatter(
            coords[mask, 0], coords[mask, 1],
            c=CLUSTER_COLORS.get(c, "grey"),
            label=f"{c}: {CLUSTER_LABELS.get(c, '')}",
            alpha=0.55, s=15, linewidths=0,
        )
        cx, cy = coords[mask, 0].mean(), coords[mask, 1].mean()
        ax.annotate(
            CLUSTER_LABELS.get(c, str(c)),
            xy=(cx, cy),
            fontsize=9, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", alpha=0.7),
        )

    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)")
    ax.set_title("Customer Segments — PCA 2D Projection")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    return fig


def plot_3d_rfm(rfm: pd.DataFrame) -> plt.Figure:
    """
    3D scatter of (Recency, Frequency, Monetary) coloured by cluster.
    """
    fig = plt.figure(figsize=(11, 7))
    ax = fig.add_subplot(111, projection="3d")

    for c in sorted(rfm["Cluster"].unique()):
        sub = rfm[rfm["Cluster"] == c]
        ax.scatter(
            sub["Recency"], sub["Frequency"], sub["Monetary"],
            c=CLUSTER_COLORS.get(c, "grey"),
            label=f"{c}: {CLUSTER_LABELS.get(c, '')}",
            alpha=0.4, s=10,
        )

    ax.set_xlabel("Recency (days)")
    ax.set_ylabel("Frequency")
    ax.set_zlabel("Monetary (£)")
    ax.set_title("3D RFM — Customer Segments")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_radar(profile_df: pd.DataFrame) -> plt.Figure:
    """
    Spider / radar chart comparing normalised RFM means per cluster.
    """
    metrics = ["Recency_mean", "Frequency_mean", "Monetary_mean"]
    labels = ["Recency\n(lower = better)", "Frequency", "Monetary"]
    N = len(metrics)

    # Normalise 0-1, invert Recency so 'better' is always outward
    normed = profile_df[metrics].copy()
    for m in metrics:
        mn, mx = normed[m].min(), normed[m].max()
        normed[m] = (normed[m] - mn) / (mx - mn + 1e-9)
    normed["Recency_mean"] = 1 - normed["Recency_mean"]  # invert

    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))

    for c in normed.index:
        values = normed.loc[c, metrics].tolist()
        values += values[:1]
        ax.plot(angles, values, linewidth=2, color=CLUSTER_COLORS.get(c, "grey"),
                label=f"{c}: {CLUSTER_LABELS.get(c, '')}")
        ax.fill(angles, values, alpha=0.1, color=CLUSTER_COLORS.get(c, "grey"))

    ax.set_thetagrids(np.degrees(angles[:-1]), labels, fontsize=10)
    ax.set_ylim(0, 1)
    ax.set_title("Cluster Profiles — Radar Chart\n(Recency inverted: higher = more recent)",
                 fontsize=12, pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), fontsize=9)
    fig.tight_layout()
    return fig


def plot_revenue_bars(revenue_df: pd.DataFrame) -> plt.Figure:
    """
    Dual bar chart: % of customers vs % of revenue per cluster.
    """
    fig, ax = plt.subplots(figsize=(9, 5))
    clusters = revenue_df.index.tolist()
    x = np.arange(len(clusters))
    width = 0.35
    colors = [CLUSTER_COLORS.get(c, "grey") for c in clusters]

    cust_bars = ax.bar(x - width / 2, revenue_df["Customer %"], width,
                       color=colors, alpha=0.6, label="% of Customers")
    rev_bars = ax.bar(x + width / 2, revenue_df["Revenue %"], width,
                      color=colors, alpha=0.95, label="% of Revenue")

    for bar in list(cust_bars) + list(rev_bars):
        ax.annotate(f"{bar.get_height():.1f}%",
                    xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{c}\n{revenue_df.loc[c, 'Segment Label']}" for c in clusters], fontsize=9
    )
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Customer Distribution vs Revenue Contribution by Segment")
    ax.legend()

    # Annotation for champions cluster
    champ = revenue_df[revenue_df["Revenue %"] == revenue_df["Revenue %"].max()].index[0]
    rev_pct = revenue_df.loc[champ, "Revenue %"]
    cust_pct = revenue_df.loc[champ, "Customer %"]
    ax.annotate(
        f"← {cust_pct:.0f}% of customers\ngenerate {rev_pct:.0f}% of revenue",
        xy=(list(clusters).index(champ) + width / 2, rev_pct),
        xytext=(15, -20), textcoords="offset points",
        fontsize=8.5, color="#e15759",
        arrowprops=dict(arrowstyle="->", color="#e15759"),
    )
    fig.tight_layout()
    return fig

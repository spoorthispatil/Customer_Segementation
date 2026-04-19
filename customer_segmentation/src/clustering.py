"""
clustering.py
─────────────
K selection, model fitting, and algorithm comparison.

Usage
-----
    from src.clustering import (
        find_optimal_k, fit_kmeans, compare_algorithms, profile_clusters
    )
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

from src.config import (
    DBSCAN_EPS,
    DBSCAN_MIN_SAMPLES,
    K_RANGE,
    KMEANS_N_INIT,
    N_CLUSTERS,
    RANDOM_STATE,
)


# ── Public API ─────────────────────────────────────────────────────────────

def find_optimal_k(X: np.ndarray) -> pd.DataFrame:
    """
    Compute clustering metrics across a range of K values.

    Parameters
    ----------
    X : np.ndarray
        Scaled feature matrix.

    Returns
    -------
    pd.DataFrame
        Columns: k, inertia, silhouette, davies_bouldin, calinski_harabasz.
    """
    rows = []
    for k in K_RANGE:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=KMEANS_N_INIT)
        labels = km.fit_predict(X)
        rows.append(
            {
                "k": k,
                "inertia": round(km.inertia_, 2),
                "silhouette": round(silhouette_score(X, labels), 4),
                "davies_bouldin": round(davies_bouldin_score(X, labels), 4),
                "calinski_harabasz": round(calinski_harabasz_score(X, labels), 1),
            }
        )
    return pd.DataFrame(rows).set_index("k")


def fit_kmeans(X: np.ndarray, n_clusters: int = N_CLUSTERS) -> KMeans:
    """
    Fit K-Means with the chosen number of clusters.

    Parameters
    ----------
    X : np.ndarray
        Scaled feature matrix.
    n_clusters : int
        Number of clusters (default from config.py).

    Returns
    -------
    KMeans
        Fitted estimator.
    """
    km = KMeans(n_clusters=n_clusters, random_state=RANDOM_STATE, n_init=KMEANS_N_INIT)
    km.fit(X)
    return km


def compare_algorithms(X: np.ndarray) -> pd.DataFrame:
    """
    Compare K-Means, Agglomerative, and DBSCAN on the same data.

    Returns a summary table with silhouette, Davies-Bouldin, and
    Calinski-Harabasz scores for each algorithm (K-Means and Agglom at
    N_CLUSTERS; DBSCAN auto-detects clusters).

    Parameters
    ----------
    X : np.ndarray
        Scaled feature matrix.

    Returns
    -------
    pd.DataFrame
        Summary table indexed by algorithm name.
    """
    rows = []

    # K-Means
    km = fit_kmeans(X)
    km_labels = km.labels_
    rows.append(_metrics_row("K-Means (k=4)", km_labels, X))

    # Agglomerative
    agg = AgglomerativeClustering(n_clusters=N_CLUSTERS)
    agg_labels = agg.fit_predict(X)
    rows.append(_metrics_row("Agglomerative (k=4)", agg_labels, X))

    # DBSCAN
    db = DBSCAN(eps=DBSCAN_EPS, min_samples=DBSCAN_MIN_SAMPLES)
    db_labels = db.fit_predict(X)
    n_db_clusters = len(set(db_labels)) - (1 if -1 in db_labels else 0)
    n_noise = int((db_labels == -1).sum())
    noise_pct = round(n_noise / len(db_labels) * 100, 1)
    if n_db_clusters >= 2:
        mask = db_labels != -1
        row = _metrics_row(
            f"DBSCAN ({n_db_clusters} clusters, {noise_pct}% noise)",
            db_labels[mask],
            X[mask],
        )
    else:
        row = {
            "Algorithm": f"DBSCAN ({n_db_clusters} cluster, {noise_pct}% noise)",
            "Silhouette": "N/A — collapsed to 1 cluster",
            "Davies-Bouldin": "—",
            "Calinski-Harabasz": "—",
            "Note": "eps=0.5 too large for this data density",
        }
    rows.append(row)

    return pd.DataFrame(rows).set_index("Algorithm")


def profile_clusters(rfm: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    """
    Build a business-readable cluster profile table.

    Parameters
    ----------
    rfm : pd.DataFrame
        RFM dataframe (raw values, not log-transformed).
    labels : np.ndarray
        Cluster label per customer.

    Returns
    -------
    pd.DataFrame
        Profile with original-scale RFM means, customer count/%, revenue/%.
    """
    df = rfm[["CustomerID", "Recency", "Frequency", "Monetary"]].copy()
    df["Cluster"] = labels

    total_revenue = df["Monetary"].sum()
    total_customers = len(df)

    profile = (
        df.groupby("Cluster")
        .agg(
            Recency_mean=("Recency", "mean"),
            Frequency_mean=("Frequency", "mean"),
            Monetary_mean=("Monetary", "mean"),
            Count=("CustomerID", "count"),
            Total_Revenue=("Monetary", "sum"),
        )
        .round(1)
    )
    profile["Revenue_pct"] = (profile["Total_Revenue"] / total_revenue * 100).round(1)
    profile["Customer_pct"] = (profile["Count"] / total_customers * 100).round(1)
    return profile


# ── Private helpers ────────────────────────────────────────────────────────

def _metrics_row(name: str, labels: np.ndarray, X: np.ndarray) -> dict:
    return {
        "Algorithm": name,
        "Silhouette": round(silhouette_score(X, labels), 3),
        "Davies-Bouldin": round(davies_bouldin_score(X, labels), 3),
        "Calinski-Harabasz": round(calinski_harabasz_score(X, labels), 0),
        "Note": "",
    }

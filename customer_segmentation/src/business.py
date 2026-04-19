"""
business.py
───────────
Revenue quantification, CLV estimation, and ROI modelling per cluster.

Usage
-----
    from src.business import (
        compute_revenue_summary, estimate_clv, estimate_campaign_roi
    )
"""

from __future__ import annotations

import pandas as pd

from src.config import (
    CLUSTER_LABELS,
    EMAIL_CAMPAIGN_COST_PER_CUSTOMER,
    REENGAGEMENT_CONVERSION_RATE,
)


# ── Public API ─────────────────────────────────────────────────────────────

def compute_revenue_summary(rfm: pd.DataFrame, labels) -> pd.DataFrame:
    """
    Build a revenue attribution table by cluster.

    Parameters
    ----------
    rfm : pd.DataFrame
        RFM dataframe with CustomerID and Monetary columns.
    labels : array-like
        Cluster assignments aligned with rfm rows.

    Returns
    -------
    pd.DataFrame
        Cluster | Label | Customers | Revenue (£) | Revenue % | Avg Order (£)
    """
    df = rfm[["CustomerID", "Recency", "Frequency", "Monetary"]].copy()
    df["Cluster"] = labels
    total_rev = df["Monetary"].sum()
    total_cust = len(df)

    rows = []
    for c in sorted(df["Cluster"].unique()):
        sub = df[df["Cluster"] == c]
        rev = sub["Monetary"].sum()
        n = len(sub)
        rows.append(
            {
                "Cluster": c,
                "Segment Label": CLUSTER_LABELS.get(c, f"Cluster {c}"),
                "Customers": n,
                "Customer %": round(n / total_cust * 100, 1),
                "Revenue (£)": round(rev, 0),
                "Revenue %": round(rev / total_rev * 100, 1),
                "Avg Monetary (£)": round(sub["Monetary"].mean(), 0),
                "Avg Frequency": round(sub["Frequency"].mean(), 1),
                "Avg Recency (days)": round(sub["Recency"].mean(), 0),
            }
        )
    return pd.DataFrame(rows).set_index("Cluster")


def estimate_clv(revenue_summary: pd.DataFrame, years: int = 3) -> pd.DataFrame:
    """
    Simplified CLV = Avg Monetary × Avg Annual Frequency × years.

    Frequency here is total invoices over the dataset period (~13 months),
    so we annualise (÷ 1.08) before projecting.

    Parameters
    ----------
    revenue_summary : pd.DataFrame
        Output of compute_revenue_summary.
    years : int
        Projection horizon in years (default 3).

    Returns
    -------
    pd.DataFrame
        Original table with added CLV_3yr (£) column.
    """
    df = revenue_summary.copy()
    annual_freq = df["Avg Frequency"] / 1.08          # dataset spans ~13 months
    df[f"Est. CLV ({years}yr, £)"] = (
        (df["Avg Monetary (£)"] * annual_freq * years).round(0)
    )
    return df


def estimate_campaign_roi(
    revenue_summary: pd.DataFrame,
    target_cluster: int,
    cost_per_customer: float = EMAIL_CAMPAIGN_COST_PER_CUSTOMER,
    conversion_rate: float = REENGAGEMENT_CONVERSION_RATE,
) -> dict:
    """
    Estimate ROI for a re-engagement email campaign on a single cluster.

    Parameters
    ----------
    revenue_summary : pd.DataFrame
        Output of compute_revenue_summary.
    target_cluster : int
        Cluster ID to target.
    cost_per_customer : float
        Campaign cost per customer in £.
    conversion_rate : float
        Expected fraction of customers who make a purchase.

    Returns
    -------
    dict
        Keys: customers_targeted, total_cost, expected_conversions,
              avg_order_value, expected_revenue, net_roi, roi_pct.
    """
    row = revenue_summary.loc[target_cluster]
    n = int(row["Customers"])
    avg_order = float(row["Avg Monetary (£)"])

    total_cost = n * cost_per_customer
    expected_conversions = n * conversion_rate
    expected_revenue = expected_conversions * avg_order
    net_roi = expected_revenue - total_cost
    roi_pct = (net_roi / total_cost) * 100 if total_cost > 0 else 0.0

    return {
        "customers_targeted": n,
        "total_cost_£": round(total_cost, 0),
        "expected_conversions": round(expected_conversions, 0),
        "avg_order_value_£": round(avg_order, 0),
        "expected_revenue_£": round(expected_revenue, 0),
        "net_roi_£": round(net_roi, 0),
        "roi_pct": round(roi_pct, 1),
    }

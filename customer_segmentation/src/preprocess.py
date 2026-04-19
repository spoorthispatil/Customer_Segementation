"""
preprocess.py
─────────────
Data loading, cleaning, and RFM feature engineering.

Usage
-----
    from src.preprocess import load_data, compute_rfm, transform_rfm, scale_rfm
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.config import DATA_PATH, DATA_ENCODING, REFERENCE_DATE_OFFSET_DAYS


# ── Public API ─────────────────────────────────────────────────────────────

def load_data(path: str = DATA_PATH, encoding: str = DATA_ENCODING) -> pd.DataFrame:
    """
    Load the raw Online Retail CSV.

    Parameters
    ----------
    path : str
        Path to OnlineRetail.csv (relative to project root).
    encoding : str
        File encoding (default: latin1).

    Returns
    -------
    pd.DataFrame
        Cleaned transaction-level dataframe with TotalPrice column added.
    """
    df = pd.read_csv(path, encoding=encoding)
    df = _clean(df)
    return df


def compute_rfm(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate transaction data to customer-level RFM features.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned transaction dataframe (output of load_data).

    Returns
    -------
    pd.DataFrame
        Customer-level RFM dataframe with columns [CustomerID, Recency,
        Frequency, Monetary].
    """
    reference_date = df["InvoiceDate"].max() + pd.Timedelta(days=REFERENCE_DATE_OFFSET_DAYS)
    rfm = (
        df.groupby("CustomerID")
        .agg(
            Recency=("InvoiceDate", lambda x: (reference_date - x.max()).days),
            Frequency=("InvoiceNo", "count"),
            Monetary=("TotalPrice", "sum"),
        )
        .reset_index()
    )
    return rfm


def transform_rfm(rfm: pd.DataFrame) -> pd.DataFrame:
    """
    Apply log1p transform to all three RFM features to reduce skew.

    Adds columns Recency_log, Frequency_log, Monetary_log and attaches
    a before/after skewness summary as rfm.attrs['skewness_summary'].

    Parameters
    ----------
    rfm : pd.DataFrame
        Raw RFM dataframe from compute_rfm.

    Returns
    -------
    pd.DataFrame
        RFM dataframe with additional log-transformed columns.
    """
    rfm = rfm.copy()
    for col in ["Recency", "Frequency", "Monetary"]:
        rfm[f"{col}_log"] = np.log1p(rfm[col])

    before = rfm[["Recency", "Frequency", "Monetary"]].skew()
    after = rfm[["Recency_log", "Frequency_log", "Monetary_log"]].skew()
    rfm.attrs["skewness_summary"] = pd.DataFrame(
        {"Before log1p": before.values, "After log1p": after.values},
        index=["Recency", "Frequency", "Monetary"],
    ).round(3)
    return rfm


def scale_rfm(rfm: pd.DataFrame) -> tuple[np.ndarray, StandardScaler]:
    """
    StandardScale the log-transformed RFM features.

    Parameters
    ----------
    rfm : pd.DataFrame
        Output of transform_rfm (must contain *_log columns).

    Returns
    -------
    X : np.ndarray, shape (n_customers, 3)
        Scaled feature matrix ready for clustering.
    scaler : StandardScaler
        Fitted scaler (save with joblib for scoring new customers).
    """
    features = rfm[["Recency_log", "Frequency_log", "Monetary_log"]].values
    scaler = StandardScaler()
    X = scaler.fit_transform(features)
    return X, scaler


# ── Private helpers ────────────────────────────────────────────────────────

def _clean(df: pd.DataFrame) -> pd.DataFrame:
    """Remove cancellations, missing IDs, and zero/negative prices."""
    df = df[~df["InvoiceNo"].astype(str).str.startswith("C")]
    df = df.dropna(subset=["CustomerID"])
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]
    df = df[df["TotalPrice"] > 0]
    return df

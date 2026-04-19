# Customer Segmentation — RFM + K-Means Clustering

**Improved portfolio version** — locally runnable, modular, business-framed.

---

## Executive Summary

4,338 customers from the UCI Online Retail dataset (UK e-commerce, Dec 2010 – Dec 2011) were segmented into **4 behavioural groups** using RFM analysis and K-Means clustering.

| Cluster | Segment | Customers | Revenue |
|---|---|---|---|
| 2 | Champions | 20.0 % | **68.6 %** |
| 3 | Loyal Regulars | 28.1 % | 20.8 % |
| 1 | New / Occasional | 20.1 % | 6.0 % |
| 0 | Churned / Inactive | 31.7 % | 4.6 % |

**Key insight:** 20% of customers generate 68.6% of revenue. A targeted win-back campaign against the Churned segment (£5/email, 15% conversion) delivers an estimated **119% ROI**.

---

## Project Structure

```
.
├── data/
│   └── OnlineRetail.csv          # Raw dataset
├── notebooks/
│   └── customer_segmentation_improved.ipynb
├── src/
│   ├── config.py                 # All constants (paths, K, colours)
│   ├── preprocess.py             # load_data(), compute_rfm(), transform_rfm(), scale_rfm()
│   ├── clustering.py             # find_optimal_k(), fit_kmeans(), compare_algorithms()
│   ├── business.py               # compute_revenue_summary(), estimate_clv(), estimate_campaign_roi()
│   └── visualise.py              # All chart functions (returns matplotlib Figure)
├── outputs/
│   ├── data/
│   │   ├── rfm_labelled.csv
│   │   └── revenue_summary.csv
│   ├── figures/                  # 8 saved charts
│   └── models/
│       ├── scaler.pkl            # Fitted StandardScaler
│       └── kmeans_k4.pkl         # Trained K-Means model
└── requirements.txt
```

---

## How to Run

```bash
# 1. Clone / unzip project
cd Customer_Segmentation_Improved

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the notebook
jupyter notebook notebooks/customer_segmentation_improved.ipynb
```

**No Google Colab required. No file uploads. Run from the repo root.**

---

## Improvements Over Original

| Area | Original | Improved |
|---|---|---|
| **Reproducibility** | `from google.colab import files` — Colab-only | `pd.read_csv('data/OnlineRetail.csv')` — fully local |
| **Code quality** | Single flat notebook | Modular `src/` package with docstrings, type hints, `config.py` |
| **Transforms** | log1p on Monetary only | log1p on all 3 RFM features; before/after skewness table |
| **K selection** | Elbow + Silhouette | Elbow + Silhouette + Davies-Bouldin + Calinski-Harabasz |
| **Algorithm comparison** | Stated K-Means is best | Quantitative comparison: K-Means vs Agglomerative vs DBSCAN |
| **Visualisation** | Static matplotlib | PCA scatter, 3D RFM, radar chart, revenue bar chart — all annotated |
| **Business framing** | "Cluster 0 = loyalty programme" | Revenue attribution, 3-year CLV, ROI per campaign, revenue-at-risk |
| **Deployment** | None | `joblib` model artifacts + inference code snippet |

---

## Scoring New Customers

```python
import joblib, numpy as np
from src.config import CLUSTER_LABELS

scaler = joblib.load('outputs/models/scaler.pkl')
kmeans = joblib.load('outputs/models/kmeans_k4.pkl')

# Recency=30 days, Frequency=8 invoices, Monetary=£450
X_new = scaler.transform([[np.log1p(30), np.log1p(8), np.log1p(450)]])
segment = kmeans.predict(X_new)[0]
print(f"Segment: {CLUSTER_LABELS[segment]}")
```

---

## Key Technical Decisions

**Why log1p all three features?**  
Frequency skewness = 18.1 (before) → −0.01 (after). Recency = 1.25 → −0.38. K-Means uses Euclidean distance; extreme skew means cluster boundaries track outliers, not typical behaviour.

**Why K=4?**  
Elbow deflects at K=4 (marginal WCSS gain <15%/step). Silhouette peaks at K=2 (too coarse). DB index local minimum near K=4. Four clusters map cleanly to four actionable marketing tracks.

**Why not DBSCAN or Agglomerative?**  
Quantified: Agglomerative Silhouette = 0.205 vs K-Means = 0.308. DBSCAN collapses to 1 cluster at any practical eps — log-scaled RFM data is not density-separated.

---

## Dataset

UCI Online Retail Dataset — [https://archive.ics.uci.edu/ml/datasets/online+retail](https://archive.ics.uci.edu/ml/datasets/online+retail)  
UK-based online retail, 2010–2011 · 541,909 transactions · 4,338 valid customers after cleaning.

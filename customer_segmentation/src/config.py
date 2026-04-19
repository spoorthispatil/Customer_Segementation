"""
Project-wide configuration constants.
Edit this file to change dataset paths, model parameters, or visual settings.
"""

# ── Paths ──────────────────────────────────────────────────────────────────
DATA_PATH = "data/OnlineRetail.csv"
MODEL_OUTPUT_DIR = "outputs/models"
FIGURE_OUTPUT_DIR = "outputs/figures"

# ── Data settings ──────────────────────────────────────────────────────────
DATA_ENCODING = "latin1"
REFERENCE_DATE_OFFSET_DAYS = 1   # days added to max(InvoiceDate)

# ── Modelling ──────────────────────────────────────────────────────────────
N_CLUSTERS = 4
RANDOM_STATE = 42
KMEANS_N_INIT = 10
K_RANGE = range(2, 10)

# DBSCAN
DBSCAN_EPS = 0.5
DBSCAN_MIN_SAMPLES = 5

# ── Business / ROI assumptions ─────────────────────────────────────────────
EMAIL_CAMPAIGN_COST_PER_CUSTOMER = 5.0   # £ per customer
REENGAGEMENT_CONVERSION_RATE = 0.15       # 15 % assumed lift
AVG_ORDER_VALUE_MULTIPLIER = 1.0          # use actual avg monetary

# ── Cluster label mapping ──────────────────────────────────────────────────
# Populated at runtime in preprocess.py after profiling
CLUSTER_LABELS = {
    0: "Churned / Inactive",
    1: "New / Occasional",
    2: "Champions",
    3: "Loyal Regulars",
}

CLUSTER_COLORS = {
    0: "#e15759",
    1: "#f28e2b",
    2: "#4e79a7",
    3: "#59a14f",
}

# ── Visual theme ───────────────────────────────────────────────────────────
FIGURE_DPI = 150
FONT_FAMILY = "DejaVu Sans"

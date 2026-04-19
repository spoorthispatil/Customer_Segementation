"""
app.py — Customer Segmentation Explorer
Run with: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import joblib
import os
import sys

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Customer Segmentation Explorer",
    page_icon="🧩",
    layout="wide",
)
st.markdown("""
    <style>
    [data-testid="stDeployButton"] { display: none; }
    .stDeployButton { display: none; }
    header [data-testid="stToolbar"] { display: none; }
    </style>
""", unsafe_allow_html=True)

# ── Paths (works whether run from repo root or streamlit_app/) ─────────────
BASE = os.path.dirname(os.path.abspath(__file__))
SEGMENTATION_DIR = os.path.join(BASE, '..', 'customer_segmentation')

sys.path.insert(0, SEGMENTATION_DIR)
MODEL_PATH  = os.path.join(SEGMENTATION_DIR, 'outputs', 'models', 'kmeans_k4.pkl')
SCALER_PATH = os.path.join(SEGMENTATION_DIR, 'outputs', 'models', 'scaler.pkl')
DATA_PATH   = os.path.join(SEGMENTATION_DIR, 'outputs', 'data', 'rfm_labelled.csv')

# ── Segment config ─────────────────────────────────────────────────────────
SEGMENT_LABELS = {
    0: "Churned / Inactive",
    1: "New / Occasional",
    2: "Champions",
    3: "Loyal Regulars",
}
SEGMENT_COLORS = {
    0: "#e15759",
    1: "#f28e2b",
    2: "#4e79a7",
    3: "#59a14f",
}
SEGMENT_STRATEGIES = {
    0: "**Win-back campaign** — send a 'We miss you' email with a 15% discount coupon. Sunset after 2 non-responses.",
    1: "**Onboarding nurture** — 3-email drip sequence (Day 7, 14, 30) with product highlights and first-repeat discount.",
    2: "**VIP loyalty tier** — early product access, personalised upsell, referral programme. Monitor Recency weekly.",
    3: "**Cross-sell & upgrade** — offer tier-upgrade incentive based on purchase count milestone. Cross-sell complementary categories.",
}

# ── Load assets ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH), joblib.load(SCALER_PATH)

@st.cache_data
def load_rfm():
    return pd.read_csv(DATA_PATH)

# ── Header ──────────────────────────────────────────────────────────────────
st.title("🧩 Customer Segmentation Explorer")
st.markdown(
    "Built on the UCI Online Retail dataset · **4,338 customers · 4 segments · K-Means + RFM**"
)
st.divider()

# ── Sidebar ──────────────────────────────────────────────────────────────────
st.sidebar.header("⚙️ Controls")
page = st.sidebar.radio(
    "View",
    ["📊 Segment Overview", "🔍 Score a New Customer", "📋 Full Data Explorer"],
)

# ── Load data ────────────────────────────────────────────────────────────────
try:
    kmeans, scaler = load_model()
    rfm = load_rfm()
    data_loaded = True
except FileNotFoundError:
    st.error(
        "Model files not found. Run the segmentation notebook first to generate "
        "`outputs/models/kmeans_k4.pkl` and `outputs/data/rfm_labelled.csv`."
    )
    data_loaded = False

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1: Segment Overview
# ══════════════════════════════════════════════════════════════════════════════
if page == "📊 Segment Overview" and data_loaded:

    # KPI row
    total_rev = rfm['Monetary'].sum()
    cols = st.columns(4)
    for c, (seg_id, label) in zip(cols, SEGMENT_LABELS.items()):
        sub = rfm[rfm['Cluster'] == seg_id]
        rev_pct = sub['Monetary'].sum() / total_rev * 100
        cols[c if isinstance(c, int) else list(cols).index(c)].metric(
            label=f"Cluster {seg_id}: {label}",
            value=f"{len(sub):,} customers",
            delta=f"{rev_pct:.1f}% of revenue",
        )

    # Actually use enumerate to fix the metric display
    st.markdown("### Segment KPIs")
    kpi_cols = st.columns(4)
    for i, (seg_id, label) in enumerate(SEGMENT_LABELS.items()):
        sub = rfm[rfm['Cluster'] == seg_id]
        rev = sub['Monetary'].sum()
        rev_pct = rev / total_rev * 100
        with kpi_cols[i]:
            color = SEGMENT_COLORS[seg_id]
            st.markdown(
                f"""<div style='background:{color}20;border-left:4px solid {color};
                padding:12px;border-radius:6px;margin-bottom:8px'>
                <b style='color:{color}'>{label}</b><br>
                <span style='font-size:1.5em;font-weight:bold'>{len(sub):,}</span> customers<br>
                <span style='color:{color};font-weight:bold'>£{rev:,.0f}</span> revenue
                ({rev_pct:.1f}%)</div>""",
                unsafe_allow_html=True,
            )

    st.divider()

    # Charts
    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.markdown("#### Customer vs Revenue Split")
        matplotlib.use('Agg')
        fig, ax = plt.subplots(figsize=(6, 3.5))
        seg_ids = list(SEGMENT_LABELS.keys())
        labels_short = [SEGMENT_LABELS[s].replace(' / ','\n') for s in seg_ids]
        cust_pcts = [len(rfm[rfm['Cluster']==s])/len(rfm)*100 for s in seg_ids]
        rev_pcts  = [rfm[rfm['Cluster']==s]['Monetary'].sum()/total_rev*100 for s in seg_ids]
        x = np.arange(4); w = 0.35
        ax.bar(x-w/2, cust_pcts, w, label='% Customers',
               color=[SEGMENT_COLORS[s] for s in seg_ids], alpha=0.6)
        ax.bar(x+w/2, rev_pcts, w, label='% Revenue',
               color=[SEGMENT_COLORS[s] for s in seg_ids], alpha=0.95)
        ax.set_xticks(x); ax.set_xticklabels(labels_short, fontsize=8)
        ax.set_ylabel('%'); ax.legend(fontsize=8)
        ax.spines[['top','right']].set_visible(False)
        for i, (cp, rp) in enumerate(zip(cust_pcts, rev_pcts)):
            ax.text(i-w/2, cp+0.3, f'{cp:.0f}%', ha='center', fontsize=7)
            ax.text(i+w/2, rp+0.3, f'{rp:.0f}%', ha='center', fontsize=7)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with chart_col2:
        st.markdown("#### Average RFM by Segment")
        profile = rfm.groupby('Cluster')[['Recency','Frequency','Monetary']].mean().round(1)
        profile.index = [SEGMENT_LABELS[i] for i in profile.index]
        st.dataframe(
            profile.style.background_gradient(cmap='RdYlGn_r', subset=['Recency'])
                         .background_gradient(cmap='RdYlGn', subset=['Frequency','Monetary'])
                         .format({'Recency':'{:.0f}d', 'Frequency':'{:.0f}', 'Monetary':'£{:.0f}'}),
            use_container_width=True,
        )

    st.divider()
    st.markdown("### Recommended Strategy per Segment")
    for seg_id, strategy in SEGMENT_STRATEGIES.items():
        color = SEGMENT_COLORS[seg_id]
        st.markdown(
            f"**<span style='color:{color}'>{SEGMENT_LABELS[seg_id]}</span>** — {strategy}",
            unsafe_allow_html=True,
        )


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2: Score a New Customer
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔍 Score a New Customer" and data_loaded:

    st.markdown("### Score a New Customer in Real Time")
    st.markdown("Enter a customer's RFM values to predict their segment instantly.")

    col1, col2, col3 = st.columns(3)
    with col1:
        recency   = st.number_input("Recency (days since last purchase)", min_value=1, max_value=730, value=45)
    with col2:
        frequency = st.number_input("Frequency (total orders)", min_value=1, max_value=500, value=12)
    with col3:
        monetary  = st.number_input("Monetary (total £ spent)", min_value=1.0, max_value=50000.0, value=380.0)

    if st.button("🔮 Predict Segment", type="primary"):
        X_new = scaler.transform([[np.log1p(recency), np.log1p(frequency), np.log1p(monetary)]])
        segment = int(kmeans.predict(X_new)[0])
        label   = SEGMENT_LABELS[segment]
        color   = SEGMENT_COLORS[segment]
        strategy = SEGMENT_STRATEGIES[segment]

        st.markdown(
            f"""<div style='background:{color}20;border:2px solid {color};
            padding:20px;border-radius:10px;margin-top:16px'>
            <h2 style='color:{color};margin:0'>Segment {segment}: {label}</h2>
            <p style='margin:8px 0 0 0;font-size:1.05em'>{strategy}</p>
            </div>""",
            unsafe_allow_html=True,
        )

        # Show where this customer sits in the distribution
        st.markdown("#### How this customer compares to segment averages")
        seg_avg = rfm[rfm['Cluster']==segment][['Recency','Frequency','Monetary']].mean()
        comp_df = pd.DataFrame({
            'Metric': ['Recency (days)','Frequency','Monetary (£)'],
            'This Customer': [recency, frequency, monetary],
            'Segment Avg': [seg_avg['Recency'], seg_avg['Frequency'], seg_avg['Monetary']],
        })
        comp_df['vs Avg'] = (
            (comp_df['This Customer'] - comp_df['Segment Avg'])
            / comp_df['Segment Avg'] * 100
        ).round(1)
        st.dataframe(comp_df.set_index('Metric').style.format({
            'This Customer': '{:.0f}', 'Segment Avg': '{:.0f}', 'vs Avg': '{:+.0f}%'
        }), use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3: Full Data Explorer
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📋 Full Data Explorer" and data_loaded:

    st.markdown("### Full RFM Dataset — Filtered View")

    col1, col2 = st.columns(2)
    with col1:
        selected_segments = st.multiselect(
            "Filter by Segment",
            options=list(SEGMENT_LABELS.values()),
            default=list(SEGMENT_LABELS.values()),
        )
    with col2:
        max_recency = st.slider("Max Recency (days)", 1, 374, 374)

    seg_ids_selected = [k for k, v in SEGMENT_LABELS.items() if v in selected_segments]
    filtered = rfm[
        (rfm['Cluster'].isin(seg_ids_selected)) &
        (rfm['Recency'] <= max_recency)
    ].copy()
    filtered['Segment'] = filtered['Cluster'].map(SEGMENT_LABELS)
    filtered = filtered.drop(columns=['Cluster'])

    st.markdown(f"**{len(filtered):,} customers** match filters")
    st.dataframe(
        filtered[['CustomerID','Segment','Recency','Frequency','Monetary']]
        .sort_values('Monetary', ascending=False)
        .style.format({'Recency':'{:.0f}', 'Frequency':'{:.0f}', 'Monetary':'£{:,.2f}'}),
        use_container_width=True,
        height=450,
    )

    if len(filtered) > 0:
        csv = filtered.to_csv(index=False).encode('utf-8')
        st.download_button(
            "⬇️ Download filtered CSV",
            data=csv,
            file_name="customers_filtered.csv",
            mime="text/csv",
        )

# ── Footer ───────────────────────────────────────────────────────────────────
st.divider()
st.markdown(
    "<p style='text-align:center;color:grey;font-size:0.85em'>"
    "Customer Segmentation Portfolio Project · K-Means + RFM · UCI Online Retail Dataset</p>",
    unsafe_allow_html=True,
)

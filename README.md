# Data Science Portfolio
### Three end-to-end projects — Python · SQL · NLP · ML · Deployment

> Each project is structured as a Fortune-company-ready portfolio piece:
> modular code, business framing, quantified outcomes, and reproducible pipelines.

---

## Projects at a Glance

| # | Project | Skills | Key Result |
|---|---|---|---|
| 1 | [Customer Segmentation](#1-customer-segmentation) | K-Means, RFM, Python, Streamlit | 20% of customers = 68.6% of revenue (£6.1M) |
| 2 | [SQL E-Commerce Analytics](#2-sql-e-commerce-analytics) | SQL, Cohort analysis, Funnel, Window functions | Identified £76K churn risk; 55% funnel leak |
| 3 | [NLP Sentiment Analysis](#3-nlp-sentiment-analysis) | TF-IDF, Logistic Regression, scikit-learn | 92.2% accuracy, +22pp vs rule baseline |

---

## 1. Customer Segmentation

**`/customer_segmentation/`**

Segmented 4,338 customers from the UCI Online Retail dataset into 4 behavioural groups using RFM analysis and K-Means clustering.

### What's inside
```
customer_segmentation/
├── data/OnlineRetail.csv          ← drop your dataset here
├── notebooks/customer_segmentation_improved.ipynb
├── src/
│   ├── config.py                  ← all constants
│   ├── preprocess.py              ← load_data(), compute_rfm(), transform_rfm()
│   ├── clustering.py              ← find_optimal_k(), compare_algorithms()
│   ├── business.py                ← compute_revenue_summary(), estimate_clv(), ROI
│   └── visualise.py               ← 8 chart functions
└── outputs/
    ├── models/kmeans_k4.pkl       ← trained model (inference-ready)
    ├── figures/                   ← 8 pre-generated charts
    └── data/rfm_labelled.csv
```

### Results

| Segment | Customers | Revenue | Strategy |
|---|---|---|---|
| Champions | 20.0% | **68.6% (£6.1M)** | VIP tier, upsell, referral |
| Loyal Regulars | 28.1% | 20.8% | Cross-sell, tier upgrade |
| New / Occasional | 20.1% | 6.0% | Onboarding drip (3 emails) |
| Churned / Inactive | 31.7% | 4.6% | Win-back, £5 email → 119% ROI |

### How to run
```bash
cd customer_segmentation
pip install -r requirements.txt
jupyter notebook notebooks/customer_segmentation_improved.ipynb
```

### Streamlit dashboard
```bash
cd streamlit_app
streamlit run app.py
```

---

## 2. SQL E-Commerce Analytics

**`/sql_project/`**

Four production-grade SQL analyses on a synthetic 8,000-user e-commerce database.

### Queries
| File | What it does |
|---|---|
| `01_cohort_retention.sql` | Monthly cohort retention heatmap |
| `02_conversion_funnel.sql` | Page view → purchase funnel by channel |
| `03_revenue_metrics.sql` | MoM growth, LTV by channel, ARPU by plan, revenue concentration |
| `04_churn_risk.sql` | Composite churn risk score → HIGH / MEDIUM / LOW labels |

### Key findings
- **65% Month 0→1 churn** — largest drop in the retention curve → onboarding email fix
- **View→Cart = biggest funnel leak** (only ~45% add to cart) → A/B test product page CTA
- **Referral LTV is 30% higher** than paid search → double referral programme investment
- **Top revenue decile = ~50% of total revenue** — Pareto dynamic confirmed in SQL

### Compatibility
All queries written for SQLite. Compatible with **PostgreSQL** and **BigQuery** with minor syntax changes:
- `strftime('%Y-%m', date)` → `DATE_TRUNC('month', date)`
- `julianday()` difference → `DATEDIFF(day, date1, date2)`

### How to run
```bash
cd sql_project
jupyter notebook notebooks/sql_analytics.ipynb
```

---

## 3. NLP Sentiment Analysis

**`/nlp_project/`**

3-class sentiment classifier (Positive / Neutral / Negative) on 2,000 product reviews.

### Pipeline
```
Raw review text
    → TF-IDF vectorisation (unigrams + bigrams, 8,000 features, sublinear TF)
    → Logistic Regression classifier
    → Sentiment prediction + confidence score
```

### Results

| Model | Test Accuracy | 5-fold CV |
|---|---|---|
| Rule-based baseline | 70.1% | — |
| Naive Bayes | 92.2% | 92.0% |
| Linear SVM | 92.2% | 92.0% |
| **Logistic Regression ✓** | **92.2%** | **92.0%** |

Logistic Regression selected for highest interpretability at equivalent accuracy.

### How to run
```bash
cd nlp_project
jupyter notebook notebooks/sentiment_analysis.ipynb
```

### Inference
```python
import joblib
model = joblib.load('outputs/models/sentiment_lr.pkl')
model.predict(["This product is absolutely amazing, highly recommend"])
# → ['positive']
```

---

## 4. Streamlit Dashboard

**`/streamlit_app/`**

Interactive dashboard for the customer segmentation project:
- **Segment Overview** — KPI cards, revenue attribution chart, RFM profile table
- **Score a New Customer** — real-time RFM input → segment prediction → strategy recommendation
- **Full Data Explorer** — filterable customer table with CSV export

```bash
cd streamlit_app
pip install streamlit
streamlit run app.py
```

---

## Full Setup

```bash
# 1. Clone / unzip
cd microsoft_portfolio

# 2. Install all dependencies
pip install -r requirements.txt

# 3. Download dataset
# Place OnlineRetail.csv (UCI Online Retail) in customer_segmentation/data/

# 4. Run segmentation notebook first (generates model files used by Streamlit)
cd customer_segmentation
jupyter notebook notebooks/customer_segmentation_improved.ipynb

# 5. Launch Streamlit
cd ../streamlit_app
streamlit run app.py
```

---

## Skills Demonstrated

| Skill | Where |
|---|---|
| Python (pandas, numpy, scikit-learn) | All projects |
| SQL (CTEs, window functions, aggregations) | Project 2 |
| Machine learning (K-Means, LR, SVM, NB) | Projects 1 & 3 |
| NLP (TF-IDF, text classification) | Project 3 |
| Business framing (revenue, CLV, ROI) | Project 1 |
| Deployment (Streamlit, joblib) | Project 1 + dashboard |
| Modular, reproducible code | All projects |
| Data visualisation (matplotlib, seaborn) | All projects |

---

## Resume Bullets

See `resume/resume_bullets.md` for Microsoft-format outcome-first resume bullets for each project.

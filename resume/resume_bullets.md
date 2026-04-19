# Microsoft-Style Resume Bullets
## Data Scientist / Data Analyst — Portfolio Projects

---

### Project 1: Customer Segmentation (RFM + K-Means)

- Segmented 4,338 e-commerce customers into 4 behavioural groups using RFM analysis and K-Means clustering, identifying a "Champions" cohort (20% of customers) responsible for 68.6% of total revenue (£6.1M); findings directly informed marketing budget reallocation across four distinct engagement tracks.

- Quantified £76K net ROI opportunity by modelling a targeted re-engagement email campaign against the churned segment (£5/customer, 15% conversion rate), translating unsupervised ML outputs into a concrete financial business case for stakeholder presentation.

- Improved model reproducibility and code quality by refactoring a Colab-only notebook into a modular Python package (`preprocess`, `clustering`, `business`, `visualise` modules) with type hints, docstrings, `config.py`, and `requirements.txt`; eliminated all environment-specific dependencies.

- Justified algorithm selection quantitatively by benchmarking K-Means (Silhouette: 0.308) against Agglomerative Clustering (0.205) and DBSCAN (collapsed to 1 cluster), applying a four-metric evaluation framework (Elbow, Silhouette, Davies-Bouldin, Calinski-Harabasz) to support K=4 selection.

- Deployed trained model as a Streamlit dashboard with real-time customer scoring, segment filtering, and CSV export; serialised pipeline (scaler + K-Means) via joblib for inference on new customer data without re-training.

---

### Project 2: SQL E-Commerce Analytics (Cohort + Funnel + Revenue)

- Designed and executed four production-grade SQL analyses (cohort retention, conversion funnel, revenue metrics, churn risk scoring) against an 8,000-user, 5,353-order SQLite database, surfacing a 65% Month-0→1 churn rate and a view-to-cart funnel leak affecting ~55% of sessions.

- Built a customer churn risk scoring model entirely in SQL using a composite weighted score (recency decay + order frequency decline + refund rate), producing a CRM-ready ranked table of HIGH/MEDIUM/LOW risk customers exportable for immediate campaign targeting.

- Quantified LTV by acquisition channel using window functions and CTEs, finding referral-acquired customers delivered 30% higher average LTV than paid-search customers — actionable input for channel budget optimisation.

- Computed Month-over-Month revenue growth using `LAG()` window function, ARPU by plan tier using conditional aggregation, and revenue concentration (top decile = ~50% of revenue) — all in standard SQL compatible with PostgreSQL and BigQuery.

---

### Project 3: NLP Sentiment Analysis (Product Reviews)

- Built a 3-class sentiment classifier (Positive / Neutral / Negative) on 2,000 product reviews using TF-IDF bigrams + Logistic Regression, achieving 92.2% accuracy — a 22 percentage point improvement over a rule-based keyword baseline (70.1%).

- Compared three NLP models (Logistic Regression, Naive Bayes, Linear SVM) using 5-fold cross-validation, selecting Logistic Regression for highest interpretability with equivalent accuracy (92.0% CV); analysed top predictive tokens per class to validate model behaviour and identify lexical signals.

- Identified product-level sentiment trends across 8 product categories, flagging items with >30% negative review rate for QA escalation — demonstrating how NLP pipeline outputs translate directly into operational product quality decisions.

---

## How to use these on your resume

### Format rule (Microsoft / FAANG standard):
> **[Action verb] + [what you did technically] + [scale/metric] + [business outcome]**

### Wrong (methods-first):
> "Used K-Means clustering with RFM analysis to segment customers into groups"

### Right (outcome-first):
> "Identified a 20% customer cohort driving 68.6% of revenue (£6.1M) using K-Means + RFM analysis, directly informing four-track marketing strategy"

---

## Cover letter / LinkedIn headline options

**LinkedIn headline:**
> Data Scientist | Python · SQL · NLP · ML | Customer Analytics | Open to Roles at Microsoft / FAANG

**Cover letter opening (for Microsoft DS role):**
> "I recently built a three-project portfolio covering customer segmentation (K-Means + RFM), SQL cohort analytics, and NLP sentiment classification — each framed around measurable business outcomes rather than model performance alone. The segmentation work identified a 20% customer cohort generating 68.6% of revenue and modelled a £76K ROI re-engagement campaign. I'd welcome the opportunity to apply this same outcome-oriented approach to [team name]'s data challenges."

---

## Skills section — what to list based on these projects

```
Languages:      Python, SQL (SQLite / PostgreSQL / BigQuery-compatible)
ML / Analytics: scikit-learn, K-Means, TF-IDF, Logistic Regression, SVM, Naive Bayes
Data:           pandas, numpy, scipy
Visualisation:  matplotlib, seaborn
Deployment:     Streamlit, joblib (model serialisation)
Practices:      Modular code, reproducible pipelines, business framing, A/B test design
```

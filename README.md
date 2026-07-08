# Customer Segmentation, CLV & Churn Prediction

An end-to-end customer analytics project combining proxy RFM segmentation, lifetime value 
estimation, and a churn prediction model with business-focused interpretability — built on 
the Telco Customer Churn dataset.

## Problem Statement

Customer churn is one of the most direct threats to recurring revenue in subscription 
businesses. This project identifies which customers are most likely to churn, quantifies 
the revenue at stake, and translates model output into concrete retention recommendations.

## Dataset

[Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) 
(7,043 customers, 21 features) — a single-snapshot dataset (no transaction-level history).

## Methodology

**1. Segmentation (Proxy RFM)**
Since this dataset lacks repeat-purchase history, classic RFM was adapted:
- Recency → tenure (inverted, since low tenure signals higher churn risk)
- Frequency → count of subscribed services (engagement proxy)
- Monetary → monthly charges

An early version of this segmentation mislabeled a high-churn group as "High Value" — 
investigation showed it was actually capturing newly-acquired, high-spend customers, not 
loyal ones. Segments were relabeled for accuracy after checking each group's dominant 
contract type and internet service.

**2. Customer Lifetime Value**
- Historical CLV: total revenue collected to date (`TotalCharges`)
- Predicted CLV: monthly charge × average tenure for the customer's contract type
- Refined, risk-adjusted CLV: predicted CLV weighted by each customer's model-estimated 
  churn probability

**3. Churn Prediction**
- Models compared: Logistic Regression (baseline), XGBoost (default), XGBoost (tuned via 
  RandomizedSearchCV)
- Class imbalance handled via `class_weight='balanced'` (Logistic Regression) and 
  `scale_pos_weight` (XGBoost)
- **Logistic Regression selected as the primary model** — despite a marginally lower 
  ROC-AUC than tuned XGBoost (0.842 vs 0.849), it achieved meaningfully higher recall on 
  the churn class (0.78 vs ~0.6), which matters more here: missing an actual churner is 
  costlier than a false-positive retention outreach.

**4. Interpretability**
Model coefficients (in place of SHAP, due to a local environment constraint — see 
Limitations) were used to identify churn drivers in plain business terms.

## Key Findings

- **Fiber optic internet, month-to-month contracts, and electronic check payment** are the 
  strongest churn risk factors.
- **Long-term contracts and tenure** are the strongest retention factors.
- Counter-intuitively, **streaming add-ons correlate with higher churn**, not loyalty — 
  suggesting these are price-sensitive, high-usage subscribers rather than "sticky" ones.
- Of ~$14.5M in total predicted customer lifetime value, approximately **$4.86M (33%) is 
  at risk**, once adjusted for individual churn probability.
- The largest segment by customer count carries the largest *absolute* revenue exposure, 
  while a smaller, newer high-spend segment carries the highest *risk concentration* 
  (~67% average churn probability) — making it the more efficient target for retention 
  spend per customer.

## Recommendations

- Targeted retention offers for month-to-month, Fiber optic customers within their first 
  12 months.
- Promote annual/two-year contract upgrades — the single strongest retention lever.
- Investigate service quality for streaming add-on subscribers, given their unexpectedly 
  high churn.

## Limitations

- RFM and CLV are proxy adaptations, not classic implementations, due to the dataset's 
  non-transactional structure.
- SHAP-based interpretability was substituted with model coefficients due to a local 
  Python 3.14t (free-threaded) environment lacking precompiled SHAP wheels.
- Churn probabilities include training-set customers; a production version would use 
  cross-validated out-of-fold predictions across the full customer base.

## Tools Used

Python, pandas, scikit-learn, XGBoost, matplotlib, seaborn

## How to Run

```bash
pip install pandas numpy scikit-learn xgboost matplotlib seaborn jupyter
jupyter notebook customer_segmentation_churn_clv_analysis.ipynb
```

## Project Structure

```
├── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── customer_segmentation_churn_clv_analysis.ipynb
└── README.md
```

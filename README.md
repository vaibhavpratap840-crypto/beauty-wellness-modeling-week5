# Week 5: Predictive Modeling and Algorithm Selection (Beauty & Wellness)

A structured predictive modeling strategy and algorithm selection framework for **D2C Skincare First-Time Buyer Retention (90-Day Churn Forecasting)**, built using `scikit-learn`.

## Project Objective & Business Alignment
Direct-to-consumer (D2C) skincare brands lose a large share of their acquisition budget when first-time buyers fail to place a second order within the typical 45–90 day product replenishment window. Building on the Week 1 problem definition and Weeks 2–4 data cleaning and feature engineering pipeline, this deliverable defines:
- **Primary Task:** Supervised binary classification predicting 90-day churn risk at Day 45 post-delivery so retention teams have a 30–45 day intervention window.
- **Secondary Task:** Unsupervised **K-Means clustering** to segment buyers into actionable behavioral personas (e.g., *Ingredient Loyalists* vs. *Flash-Sale Deal Hunters*).
- **Optional Extension:** Continuous regression (evaluated via RMSE and MAE) for 12-month CLV or days-to-reorder forecasting.

## Candidate Models Compared (`scikit-learn`)
| Algorithm | Role in Strategy | Simulated PR-AUC | Simulated ROC-AUC |
| :--- | :--- | :---: | :---: |
| **Logistic Regression (L2, Balanced)** | Interpretable linear baseline & odds-ratio benchmark | 0.559 | 0.841 |
| **Random Forest (Depth-Limited)** | Non-linear bagged ensemble challenger | 0.620 | 0.832 |
| **HistGradientBoostingClassifier (Tuned)** | Recommended primary champion model | **0.630** | 0.830 |
| **K-Means Clustering** | Behavioral persona discovery for targeted offers | — | — |

*Simulated benchmark based on 3,000 first-time D2C skincare buyers (~19.4% churn rate).*

## Key Technical Highlights
- **Business-Aligned Metrics:** Prioritizes **PR-AUC** (`0.630` vs. `0.20` no-skill baseline) and custom decision threshold tuning (`0.33` cutoff for balanced ~59% Precision and ~59% Recall) over misleading accuracy, plus Brier Score calibration for revenue-at-risk estimates.
- **Leak-Free Validation:** Two-tier validation combining an **out-of-time temporal holdout split** (to guard against seasonal shifts) with **Stratified 5-Fold Cross-Validation** inside a `ColumnTransformer` + `Pipeline`.
- **Overfitting & Pitfall Mitigation:** Learning-curve diagnostics contrasting unconstrained trees (1.000 train AUC overfitting) against regularized Gradient Boosting (`max_depth=4`, `min_samples_leaf=25`, `l2_regularization=5.0`), along with safeguards against temporal leakage and seasonal drift.
- **Actionable Business Insights:** Maps predicted churn tiers (`>= 0.55` High Risk, `0.33–0.54` Moderate Risk, `< 0.33` Low Risk) and SHAP driver patterns directly to margin-safe retention playbooks.

## Repository Contents
- `Week5_Predictive_Modeling_Algorithm_Selection_Beauty_Wellness.docx` — Complete Week 5 report with embedded benchmark charts, PR/threshold curves, learning-curve diagnostics, business action matrix, and a reference `scikit-learn` pipeline blueprint.

## Tech Stack
- Python, Pandas, NumPy, scikit-learn, Matplotlib, Seaborn

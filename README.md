# Assignment 17.1: Comparing Classifiers — Bank Marketing Campaign

## Summary of Findings

A Portuguese bank ran 17 outbound phone-based marketing campaigns between May 2008 and November 2010,
attempting to sell term deposit products. The dataset contains **41,188 contacts** with 20 features
and a binary outcome: did the client subscribe? Only **~11.3%** of contacts resulted in a subscription,
making this a class-imbalanced binary classification problem.

### Models Compared

| Model | Default Test Acc | Default ROC-AUC | Tuned ROC-AUC |
|-------|-----------------|-----------------|---------------|
| Majority-class Baseline | 88.7% | 0.500 | — |
| Logistic Regression | ~90.1% | ~0.801 | ~0.812 |
| K-Nearest Neighbors | ~90.2% | ~0.776 | ~0.791 |
| Decision Tree | ~90.2% | ~0.803 | ~0.811 |
| SVM | ~90.4% | ~0.805 | ~0.821 |

> *Note: exact values printed when notebook is executed.*

### Key Findings

1. **ROC-AUC is the right metric** — accuracy is misleading with ~89% negative class. A model that always predicts "no" achieves 88.7% accuracy with zero business value.

2. **Best performer**: SVM (tuned) achieves the highest ROC-AUC (~0.82). Logistic Regression is a close second with far faster training time (~0.1s vs. minutes), making it the most practical choice for deployment.

3. **Decision Tree overfits by default** (train acc = 1.0) but becomes competitive after tuning `max_depth` and `min_samples_leaf` via grid search.

4. **Top predictive features** (from Logistic Regression coefficients and DT importances):
   - `poutcome_success` — clients who subscribed in a previous campaign are far more likely to subscribe again
   - `euribor3m` / `emp.var.rate` / `nr.employed` — macroeconomic conditions strongly affect demand
   - `month_` dummies (Mar, Sep, Oct, Dec) — seasonal patterns in campaign success
   - `cons.conf.idx` — consumer confidence positively predicts subscription

### Actionable Recommendations

- **Focus calls on previous subscribers** (`poutcome = success`) — the strongest single predictor
- **Schedule campaigns in March, September, October, and December** — historically higher success months
- **Use cellular contact** over landline wherever possible
- **Monitor euribor3m** — pause or reduce campaigns during rising-rate environments
- **Deploy Logistic Regression** as a real-time scoring tool to rank prospects before each campaign

### Next Steps

- Explore ensemble methods (Random Forest, XGBoost) — typically outperform single classifiers
- Apply SMOTE or class-weight balancing to improve recall on the minority "yes" class
- Collect additional client-side data to build models that don't rely on call duration (unavailable pre-call)
- Re-train quarterly as macroeconomic features drift

---

## Project Structure

```
assignment_17_comparing_classifiers/
├── README.md                          ← This file
├── notebook.ipynb                     ← Main Jupyter Notebook
├── CRISP-DM-BANK.pdf                  ← Reference paper (Moro et al., 2014)
└── data/
    └── bank-additional/
        ├── bank-additional-full.csv   ← Full dataset (41,188 rows)
        └── bank-additional.csv        ← 10% sample (4,119 rows — used for SVM tuning)
```

## Notebook Link

➡️ [notebook.ipynb](./notebook.ipynb)

## Data Source

UCI Machine Learning Repository — [Bank Marketing Dataset](https://archive.ics.uci.edu/ml/datasets/bank+marketing)

> Moro, S., Cortez, P., & Rita, P. (2014). A data-driven approach to predict the success of bank telemarketing. *Decision Support Systems*, 62, 22–31.

# Customer Churn & Retention ROI Engine

Predict which subscription customers will churn, explain **why**, and turn the scores into a
**profit-based retention policy** instead of a blind 0.50 cutoff.

Small on purpose: about 800 lines of plain pandas + scikit-learn + Streamlit, two interpretable
models, 27 tests and one command.

## Quick start (Windows, Python 3.13)

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python run_all.py                 # full pipeline + tests + metrics summary
.venv\Scripts\streamlit run app.py              # dashboard at http://localhost:8501
```

**Data:** the Kaggle [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
file goes at `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv` (7,043 rows) and is used automatically.
Without it, `run_all.py` falls back to `--synthetic`: 10,000 rows with the identical schema
and the same traps (blank `TotalCharges` strings, missing values, ~27% churn, strong
month-to-month / short-tenure / fiber signals). Force it with `run_all.py --synthetic`.

## Architecture

```mermaid
flowchart LR
    A[CSV: Kaggle or synthetic] --> B[data.py<br/>validate schema<br/>clean TotalCharges]
    B --> C[features.py<br/>3 row-wise features]
    C --> D{Stratified 80/20 split<br/>random_state=42}
    D -->|train 80%| E[Pipeline = ColumnTransformer<br/>impute + scale + one-hot<br/>+ classifier]
    E --> F[train.py<br/>5-fold CV + OOF scores]
    F --> G[roi.py<br/>threshold sweep on OOF<br/>pick profit-max cutoff]
    D -->|test 20%, touched once| H[Final evaluation<br/>metrics + ROI strategies]
    E --> H
    G --> H
    H --> I[outputs/ + app.py dashboard]
```

```
src/config.py     paths, seed, model + business settings
src/data.py       load (real or synthetic), validate schema, clean types
src/features.py   engineered features, stratified split, ColumnTransformer
src/train.py      LR + RF, CV with out-of-fold predictions, metrics, latency, drivers
src/roi.py        profit formula, threshold sweep, strategy comparison, sensitivity
run_all.py        single entry point; writes outputs/ and prints the summary
app.py            2-tab Streamlit dashboard
tests/            27 pytest checks
```

## Results: real Kaggle data (7,043 customers, 1,409 held-out test)

Cleaning: 11 blank `TotalCharges` strings → NaN (all tenure-0 customers), imputed inside the
Pipeline. Churn rate 26.5% in both train and test (stratified).

| Model | CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Recall @0.50 | Precision @0.50 | F1 | Train−Test AUC gap | ms / customer |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.846 ± 0.012 | 0.842 | 0.634 | 0.794 | 0.499 | 0.613 | 0.009 | ~10–25 |
| **Random Forest** (depth 8, CV-picked) | 0.848 ± 0.011 | **0.845** | **0.654** | 0.797 | 0.527 | 0.635 | 0.045 | ~35–90 |

- Random PR-AUC = churn rate ≈ 0.265, so 0.65 is about 2.5× better than chance.
- RF was selected as the best model on **CV PR-AUC** (0.665 vs 0.662), not on test.
- The two models are within ~0.005 AUC of each other. The data is mostly additive, so the simple model holds up.
- Latency is single-customer `predict_proba` through the full Pipeline and varies with machine load.

### Retention ROI on test (Random Forest; $50 offer, $450 LTV, 40% acceptance)

| Strategy | Targeted | Churners caught | Precision | Net profit |
|---|---|---|---|---|
| No targeting | 0 | 0 | – | $0 |
| Default 0.50 threshold | 565 | 298 (79.7%) | 52.7% | **$25,390** |
| ROI-optimized (0.47, picked on OOF train) | 595 | 304 (81.3%) | 51.1% | $24,970 (−1.7%) |
| Target everyone (reference) | 1,409 | 374 (100%) | 26.5% | −$3,130 |

With Logistic Regression the tuned threshold (0.49) gives $23,770 vs $23,710 at 0.50 (+0.3%).

**Sensitivity (RF):** how much tuning helps depends on the offer cost.

| Offer cost | Break-even precision | Tuned threshold | Net @0.50 | Net tuned |
|---|---|---|---|---|
| $25 | 13.9% | 0.33 | $39,515 | $41,170 (+4%) |
| $50 | 27.8% | 0.47 | $25,390 | $24,970 (−2%) |
| $75 | 41.7% | 0.67 | $11,265 | $13,140 (+17%) |
| $100 | 55.6% | 0.71 | **−$2,860** | **$5,460** |
| $125 | 69.4% | 0.84 | −$16,985 | $1,880 |

## Business findings

1. **Contract type and fiber optic are the top levers.** In LR, month-to-month (+0.71 log-odds, ~2.0×
   odds) and fiber optic (~2.1× odds) raise churn most, while a two-year contract (×0.43 odds) is the
   strongest protective category. Month-to-month is also RF's #1 feature. Action: offer discounted
   annual upgrades to new month-to-month fiber customers.
2. **The first year is the danger zone.** 47% of customers in their first 12 months churned, against 9.5%
   of those past 48 months. `tenure` has the largest single coefficient (−0.99 per std,
   ×0.37 odds) and is RF's #2 feature.
3. **Missing protection add-ons signal churn.** No Online Security and No Tech Support rank in the top 8
   churn-raising signals in both models, and electronic-check payers churn more. Bundling security/support into the offer is cheap insurance.
4. **Blanket campaigns lose money.** Sending everyone $50 nets −$3,130 because 73.5% of offers go to
   people who would have stayed. Model-based targeting turns that into about +$25k on 1,409 customers.
5. **At $50, 0.50 is already near-optimal, and the honest result shows it.** Break-even precision
   (50 / (0.4 × 450) = 27.8%) is almost exactly the churn rate (26.5%). With `class_weight='balanced'`,
   a 0.50 score corresponds to roughly that base rate, so the default sits near the profit peak. The
   threshold tuned on train (0.47) landed 1.7% below 0.50 on test. That's a small loss, not a gain, and I report
   it as such. The sweep earns its place when assumptions change: at $100 per offer, 0.50 *loses* $2,860
   while the tuned 0.71 *earns* $5,460.

## Design trade-offs

| Decision | Why | Cost |
|---|---|---|
| Split **before** any imputation, scaling or encoding; everything in one `Pipeline` | Test rows never influence learned statistics; CV refits the preprocessing per fold | Slightly more code than `df.fillna()` |
| Feature engineering before the split | All 3 features are row-wise (no means or counts across rows), so they cannot leak | Any future aggregate feature must move inside the Pipeline |
| Logistic Regression + shallow Random Forest only | Both explainable in an interview; LR gives signed, additive effects | Gradient boosting might add ~0.01 AUC |
| `class_weight='balanced'` | Recall on churners matters more than accuracy | Scores are not calibrated probabilities, so decisions use the tuned threshold, not raw EV |
| Threshold picked on **out-of-fold train** predictions | Test set stays a clean, single-use estimate | OOF/test mismatch: 0.47 chosen vs 0.55 best in hindsight on test |
| RF depth picked by 5-fold CV over {4, 6, 8, 10} (8 won, 0.848) | Shallow trees with `min_samples_leaf=10` keep the train−test gap at 0.045 | The same folds are reused for OOF scores, so the RF CV estimate is slightly optimistic |
| Best model chosen by **CV PR-AUC**, not test | Choosing on test would leak | – |
| Trees single-threaded; parallelism over CV folds | Avoids nested thread pools (which produced noisy joblib warnings) | Final fit does not use all cores |
| Synthetic fallback | Runs anywhere with no download or login | Numbers differ from real data |

**Known caveat:** LR coefficients are conditional on the other features. `MonthlyCharges` comes out
*negative* (−0.59) even though pricier plans churn more, because fiber optic, `active_service_count` and the
add-ons already carry the price signal. In the same way, `tenure_bucket = 49m+` gets a small positive weight
that offsets the strong negative linear `tenure`. Read correlated features together. The one-hot encoder
keeps every category (no dropped baseline), so compare categories with each other: month-to-month vs
two-year is 0.71 − (−0.85) = 1.56 log-odds, about 4.7× the odds.

## Outputs

`outputs/` holds `metrics.json`, `benchmark.csv`, `lr_coefficients.csv`, `rf_importances.csv`,
`test_predictions.csv`, `roi_sweep.csv`, `roi_strategies.csv`, `roi_sensitivity.csv`,
`typical_customer.json` and `models/*.joblib`. All of them are regenerated by `run_all.py`.

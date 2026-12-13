# End-to-End Machine Learning Methodology

## 1. Workflow Architecture

This project implements a modular, reproducible, leakage-free Machine Learning workflow for binary classification of online shopping purchase intention (`Low` vs. `High`). Every stage is encapsulated in reusable Python modules under [`src/`](../src/) and orchestrated in the executable notebook [`notebooks/01_complete_ml_pipeline.ipynb`](../notebooks/01_complete_ml_pipeline.ipynb).

```
+-------------------------------------------------------------------+
| 1. Synthetic Data Generation (src/generate_synthetic_data.py)     |
|    - 5,000 unique customer profiles (seed=42)                     |
|    - Probabilistic binary target (Low / High)                     |
|    - Controlled raw imperfections: 45 duplicates + missing values |
+-------------------------------------------------------------------+
                                 |
                                 v
+-------------------------------------------------------------------+
| 2. Automated Data Validation (src/data_validation.py)             |
|    - Schema, dtype, domain range, and rating scale (1-5) checks   |
|    - Duplicate detection & missingness report                     |
|    - Constant / quasi-constant feature variance verification      |
+-------------------------------------------------------------------+
                                 |
                                 v
+-------------------------------------------------------------------+
| 3. Deduplication & Stratified Split (src/data_processing.py)      |
|    - Exact deduplication: 5,045 raw rows -> 5,000 unique profiles |
|    - Drop synthetic_customer_id; verify zero target leakage       |
|    - 80/20 Stratified Train-Test Split (4,000 Train / 1,000 Test) |
+-------------------------------------------------------------------+
                                 |
                                 v
+-------------------------------------------------------------------+
| 4. In-Pipeline Preprocessing & Feature Engineering                |
|    - BehavioralFeatureEngineer (5 composite behavioral features)  |
|    - ColumnTransformer:                                           |
|        * Numerical & Ratings: SimpleImputer(median) + Scaler      |
|        * Ordinal: SimpleImputer(most_frequent) + OrdinalEncoder   |
|        * Nominal: SimpleImputer(most_frequent) + OneHotEncoder    |
|        * Binary: SimpleImputer(most_frequent) + OrdinalEncoder    |
|    - VarianceThreshold(0.0)                                       |
+-------------------------------------------------------------------+
                                 |
                                 v
+-------------------------------------------------------------------+
| 5. Model Training, 5-Fold CV & Tuning (src/train.py)              |
|    - Baseline: DummyClassifier (prior strategy)                   |
|    - Logistic Regression (Default & GridSearchCV Tuned)           |
|    - Decision Tree Classifier (Default & GridSearchCV Tuned)      |
|    - Random Forest Classifier (Default & GridSearchCV Tuned)      |
|    - Selection Criterion: 5-Fold Stratified CV F1-Score (High)    |
+-------------------------------------------------------------------+
                                 |
                                 v
+-------------------------------------------------------------------+
| 6. Untouched Test Evaluation & Interpretation (src/evaluate.py)   |
|    - Accuracy, Precision, Recall, F1-Score, ROC-AUC, Confusion Mx |
|    - Error Analysis: False Positives, False Negatives, Boundaries |
|    - Multi-Method Feature Importance (Coefs, MDI, Permutation)    |
|    - Serialize winning pipeline -> models/final_pipeline.joblib   |
+-------------------------------------------------------------------+
                                 |
                                 v
+-------------------------------------------------------------------+
| 7. Interactive Inference & Web App (src/predict.py & app.py)      |
|    - Strict schema and domain input validation                    |
|    - Streamlit dashboard with Explorer, Metrics, & Predictor      |
+-------------------------------------------------------------------+
```

---

## 2. Leakage Prevention Protocol

A central engineering requirement of this project is **zero data leakage** between the training data (`4,000` records) and the untouched test set (`1,000` records):

1. **Exclusion of Identifiers and Latent Simulation Variables:**
   - `synthetic_customer_id` is removed prior to splitting and verified via `verify_no_leakage_columns()`.
   - Latent simulation variables ($\eta_i$, $p_i$, $\epsilon_i$) are never saved in the dataset.
2. **Splitting Before Statistical Imputation and Scaling:**
   - Only row-level deterministic deduplication (`5,045 -> 5,000` unique profiles) is performed before splitting.
   - The `80/20` stratified train-test split is executed **before** fitting any `SimpleImputer`, `StandardScaler`, `OrdinalEncoder`, `OneHotEncoder`, or `BehavioralFeatureEngineer` median fallbacks.
   - For the saved `data/processed/online_shopping_intention_clean.csv` file, missing values are filled using medians and modes computed **exclusively from `X_train`**.
3. **Cross-Validation Encapsulation:**
   - Every estimator is wrapped in a Scikit-learn `Pipeline` (`preprocessor` + `classifier`). During 5-fold `StratifiedKFold` cross-validation and `GridSearchCV`, all transformations are fitted solely on the 4 training folds ($3,200$ rows) and evaluated on the held-out validation fold ($800$ rows).
4. **Untouched Test Set:**
   - All hyperparameter tuning (`GridSearchCV`) and final model selection decisions use 5-fold cross-validation F1-score on `X_train`. The test set (`X_test`, $1,000$ rows) is evaluated once at the end to report unbiased generalization metrics.

---

## 3.Justification of Preprocessing & Feature Engineering Choices

| Component | Method Chosen | Methodological Justification |
| :--- | :--- | :--- |
| **Missing Numerical & Rating Values** | `SimpleImputer(strategy="median")` | Median imputation is robust to positive skewness in count and duration variables (`average_session_duration_seconds`, `previous_online_orders_90d`) and preserves central tendency on ordinal rating scales. |
| **Missing Categorical & Ordinal Values** | `SimpleImputer(strategy="most_frequent")` | Replaces missing entries (`preferred_device`, `monthly_spending_band`) with the training-fold mode without inventing synthetic category levels. |
| **Ordinal Categorical Variables** | `OrdinalEncoder` with explicit rank order + `StandardScaler` | Preserves natural monotonic ordering (`Rarely < Monthly < Bi-Weekly < Weekly`, spending brackets, and cart abandonment frequency) instead of discarding order via one-hot encoding. |
| **Nominal Categorical Variables** | `OneHotEncoder(drop="first")` | Prevents artificial ordering assumptions across unordered categories (`region_type`, `preferred_device`, `preferred_product_category`, `sale_event_type`, `product_novelty`) while avoiding collinearity (`drop="first"`) for linear models. |
| **Feature Scaling** | `StandardScaler` (Zero Mean, Unit Variance) | Essential for regularized `LogisticRegression` so L2 penalty (`C`) treats features on comparable scales and standardized coefficients can be compared directly. Kept consistent across pipelines for fair comparison. |
| **Domain Feature Engineering** | `BehavioralFeatureEngineer` (5 composite features) | Explicitly captures domain interactions: browsing depth $\times$ log duration (`engagement_intensity_index`), combined platform trust (`trust_and_usability_score`), promo $\times$ discount sensitivity (`price_promo_affinity_score`), shipping sensitivity vs. return confidence (`friction_vulnerability_score`), and historical conversion efficiency (`orders_per_session_ratio`). |

---

## 4. Primary Evaluation Metric Selection

We select **F1-Score on the positive class (`High` purchase intention)** as the primary model-selection metric, supported by **ROC-AUC** as a secondary threshold-independent ranking metric:

- **Why not Accuracy alone?** Even with a nearly balanced target distribution (`50.5% High` and `49.5% Low`), a naive baseline classifier (`DummyClassifier(strategy="prior")`) predicts a single class for all records and fails completely on one class (`Recall = 0.0` or `Precision = 0.505`). Accuracy alone also hides asymmetric trade-offs between false positives and false negatives.
- **Why F1-Score?** In e-commerce intention analysis, both **False Positives** (offering promotional incentives or priority targeting to low-intention browsers) and **False Negatives** (missing genuinely high-intention shoppers who could convert) carry operational costs. The F1-score is the harmonic mean of Precision and Recall:
  $$\text{F1} = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$
  ensuring the chosen model achieves balanced sensitivity and positive predictive value on the `High` class.

---

## 5. Decision-Support Layer: Probability, Reasons and Recommended Actions (`src/recommend.py`)

Beyond a class label, the Predict page reports the **probability of High purchase intention in percent**, **why** it is low or high, and **which actions would raise it most**. This layer only queries the saved pipeline; it adds no new model and does not retrain anything.

### 5.1 Probability and risk tier
`P(High)` from `pipeline.predict_proba` is shown as a percentage and mapped to a tier: **Low** (< 35%), **Medium / uncertain** (35%-65%), **High** (>= 65%). The middle band exists because the error analysis showed that many misclassifications fall near 0.50.

### 5.2 Why is the probability low or high? (ablation against a typical shopper)
For each input feature, its value is replaced by the *typical* value (training-split median for numeric and rating features, mode for categorical and binary features) and the model is re-queried. Because `sale_event_type` and `discount_percent_offered` obey a strict domain rule (`0%` iff `No Sale`), they are ablated jointly against a moderate reference session offer (`Regular Discount` at the training-set median discount for regular discounts) so every ablated variant remains a valid customer profile. The change in probability is that factor's impact:
- Negative impact: the current value holds the probability down relative to a typical shopper.
- Positive impact: the current value pushes it up.
Ranking uses the change in **log-odds** (scale-free), because percentage-point changes shrink when the probability is already near 0% or 100%. Percentage-point impact is also reported. This is model-agnostic, but it changes one factor at a time and therefore ignores interactions among several simultaneous changes.

### 5.3 Best actions to increase the probability (simulated what-if)
Each platform action is expressed as an **assumed** change to profile features, for example:

| Action | Assumed change in the profile |
| :--- | :--- |
| Targeted promotion | `promotion_seen_in_session`: No -> Yes |
| Wishlist nudges | `wishlist_usage`: No -> Yes |
| Free / cheaper shipping | `shipping_cost_sensitivity`: -2 levels (min 1) |
| Clear, easy returns | `return_policy_confidence`: +2 levels (max 5) |
| Secure-payment trust badges | `payment_trust`: +2 levels (max 5) |
| Simpler checkout / navigation | `website_usability`: +2 levels (max 5) |
| More payment options | `payment_options_satisfaction`: +2 levels (max 5) |
| Cart-recovery reminders | `cart_abandonment_frequency`: one level less often |
| Start a regular discount | `sale_event_type`: No Sale -> Regular Discount (`15%` off) |
| Run a time-limited flash sale | `sale_event_type` -> Flash Sale, `discount_percent_offered` at least `30%` |
| Deepen active discount | `discount_percent_offered`: `+10` percentage points (max `70%`), when a sale is active |
| Feature a New Arrival | `product_novelty`: -> `New Arrival` |

The saved model is re-queried for each action and actions are ranked by probability gain. A **combined plan** is built greedily: apply the best action, re-evaluate the remaining ones on the updated profile, repeat up to three times. Actions that cannot change the profile (already at the scale limit or not applicable) are skipped.

### 5.4 Limitations of this layer
- The effect sizes (for example "+2 levels" or "+10 percentage points") are assumptions of this tool, not measured outcomes of real interventions.
- Gains are associations learned from **synthetic** data, not causal effects, and must be presented as simulated what-if estimates.
- Attitude ratings are customer perceptions; an action such as "free shipping" is modelled as a *proxy* shift in the related rating.
- Greedy planning is not guaranteed to find the globally best combination.

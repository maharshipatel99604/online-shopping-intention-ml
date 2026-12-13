# Online Shopping Purchase Intention Prediction and Customer Behaviour Analysis Using Machine Learning

**Course:** ECSCI24302 – Machine Learning Essentials (Project-Based Learning)

---

## 1. Project Overview

This repository contains a complete, reproducible, leakage-free Machine Learning system that predicts whether a hypothetical online shopper profile exhibits **High** or **Low** purchase intention (`purchase_intention`), analyzes the behavioral and attitudinal factors associated with predicted conversion propensity, and provides an interactive **Streamlit** web application (`app.py`) for real-time inference and data exploration.

**Decision-support layer:** for any profile the app reports (1) the **probability of buying in percent** with a risk tier, (2) **why** the probability is low or high (factors compared with a typical shopper), and (3) the **best actions to increase it** with the estimated gain of each action and a combined plan (`src/recommend.py`). These are *simulated what-if* estimates from the saved model on synthetic data, not causal effects; see `docs/methodology.md` section 5.

The project implements all 20 stages of the Machine Learning lifecycle—from synthetic dataset simulation, automated data-quality validation, and 18-chart Exploratory Data Analysis (EDA) through in-pipeline feature engineering, 5-fold stratified cross-validation, hyperparameter tuning (`GridSearchCV`), untouched test-set evaluation, error analysis, multi-method feature interpretation, and automated unit testing (`pytest`).

---

## 2. Problem Statement

E-commerce platforms observe substantial browsing activity where only a fraction of customer sessions translate into strong purchase intent. Given 25 demographic, habitual, browsing, attitudinal, and session-offer/product-context features describing a customer profile and browsing session, our objective is to formulate a supervised binary classification pipeline predicting **`purchase_intention`** (`Low` vs. `High`) along with calibrated class probabilities $P(\text{High} \mid \mathbf{x})$ and $P(\text{Low} \mid \mathbf{x})$.

---

## 3. Explicit Synthetic Dataset Disclosure

> **SYNTHETIC DATA DISCLOSURE:**  
> All observations and target labels in this repository (`data/raw/online_shopping_intention_synthetic.csv` and `data/processed/online_shopping_intention_clean.csv`) are **100% synthetic**. They were generated programmatically by [`src/generate_synthetic_data.py`](src/generate_synthetic_data.py) using a fixed random seed (`RANDOM_SEED = 42`). None of the records represent real customers, real survey respondents, or empirical commercial transaction logs. The dataset is designed specifically to demonstrate a rigorous Machine Learning pipeline rather than establish empirical facts about actual consumers.

---

## 4. Features and Target Schema (27 Columns)

- **Identifier (1 column, excluded from training):** `synthetic_customer_id` (`SYN_CUST_00001`–`SYN_CUST_05000`)
- **Customer Characteristics (4 features):** `age`, `region_type`, `preferred_device`, `preferred_product_category`
- **Shopping Habits (6 features):** `shopping_frequency`, `monthly_spending_band`, `previous_online_orders_90d`, `sessions_last_30_days`, `average_session_duration_seconds`, `pages_viewed_per_session`
- **Customer Attitudes (9 ordinal ratings on 1–5 integer scale):** `discount_sensitivity`, `review_influence`, `payment_trust`, `delivery_reliability_importance`, `return_policy_confidence`, `shipping_cost_sensitivity`, `website_usability`, `payment_options_satisfaction`, `brand_loyalty`
- **Behaviour & Preferences (3 features):** `cart_abandonment_frequency`, `promotion_seen_in_session`, `wishlist_usage`
- **Session Offer & Product Context (3 features):** `sale_event_type` (`No Sale`, `Regular Discount`, `Flash Sale`, `Festival Sale`), `discount_percent_offered` (`0`–`70%`, strictly `0%` iff `No Sale`), `product_novelty` (`New Arrival`, `Regular Item`, `Clearance Item`)
- **Primary Target Variable (1 column):** `purchase_intention` (`Low` $[0]$ vs. `High` $[1]$)
- **In-Pipeline Engineered Composite Features (5 features created by `BehavioralFeatureEngineer`):** `engagement_intensity_index`, `trust_and_usability_score`, `price_promo_affinity_score`, `friction_vulnerability_score`, `orders_per_session_ratio`

See [`data/README.md`](data/README.md) and [`docs/data_generation_methodology.md`](docs/data_generation_methodology.md) for the complete 27-column data dictionary and simulation equations.

---

## 5. Architecture and Folder Structure

```text
online-shopping-intention/
├── data/
│   ├── raw/
│   │   └── online_shopping_intention_synthetic.csv   # 5,045 raw rows (5,000 base + 45 duplicates + 520 NaNs)
│   ├── processed/
│   │   └── online_shopping_intention_clean.csv       # 5,000 deduplicated & train-imputed unique records
│   └── README.md                                     # Dataset documentation & 27-column data dictionary
├── notebooks/
│   └── 01_complete_ml_pipeline.ipynb                 # Fully executed end-to-end Jupyter Notebook
├── src/
│   ├── __init__.py
│   ├── generate_synthetic_data.py                    # Reproducible synthetic dataset generator (seed=42)
│   ├── data_validation.py                            # Automated schema, missingness, duplicate & range checks
│   ├── data_processing.py                            # Deduplication, split, BehavioralFeatureEngineer & Pipeline
│   ├── exploratory_analysis.py                       # Statistical tests & 18 EDA figure generators
│   ├── train.py                                      # Model training, 5-fold StratifiedKFold CV & GridSearchCV
│   ├── evaluate.py                                   # Untouched test evaluation, error analysis & importance
│   ├── predict.py                                    # Input validation & single-profile inference module
│   ├── recommend.py                                  # Probability explanation (why) & what-if best actions
│   └── utils.py                                      # Constants, schema definitions & path helpers
├── models/
│   ├── final_pipeline.joblib                         # Serialized winning preprocessing + classification pipeline
│   └── model_metadata.json                           # Selected model metadata, schema & evaluation metrics
├── reports/
│   ├── figures/                                      # 23 saved EDA and model evaluation visualizations (.png)
│   ├── data_quality_report.json                      # Automated data-quality audit results
│   ├── eda_summary_stats.json                        # Exact statistical results from EDA
│   ├── experiment_log.csv                            # Complete 5-fold CV & tuning log across all 7 runs
│   ├── model_comparison.csv                          # Final model comparison table on untouched test set
│   ├── feature_importance.csv                        # Multi-method feature importance table
│   ├── feature_importance_summary.json               # Detailed importance & permutation importance JSON
│   ├── error_analysis_summary.json                   # Test-set error analysis summary
│   ├── misclassified_examples.csv                    # Sample False Positive & False Negative test profiles
│   ├── final_report.md                               # Complete 25-section formal college project report
│   ├── viva_questions.md                             # 37 essential viva voce questions and detailed answers
│   └── presentation_outline.md                       # 12-slide academic presentation outline
├── docs/
│   ├── data_generation_methodology.md                # Simulation equations, assumptions & limitations
│   └── methodology.md                                # Leakage prevention & ML workflow architecture
├── tests/
│   ├── __init__.py
│   ├── test_pipeline.py                              # Pipeline, leakage, inference & app tests
│   └── test_recommend.py                             # Explanation & recommended-action tests
├── app.py                                            # Interactive 6-section Streamlit web application
├── requirements.txt                                  # Project dependencies
├── README.md                                         # Repository documentation
└── .gitignore                                        # Git ignore rules
```

---

## 6. Installation & Environment Setup

### Prerequisites
- Python 3.11+ (tested with Python 3.11 in `.venv`)

### Create Virtual Environment and Install Dependencies (Windows PowerShell)

```powershell
# 1. Create a virtual environment
py -3.11 -m venv .venv

# 2. Activate the virtual environment
.\.venv\Scripts\Activate.ps1

# 3. Install required dependencies
python -m pip install -r requirements.txt
```

---

## 7. Reproducing the Complete Workflow

All commands can be run from the project root directory using `.venv\Scripts\python.exe`:

### Step 1: Regenerate the Synthetic Dataset (`seed = 42`)
```powershell
.\.venv\Scripts\python.exe -m src.generate_synthetic_data
```

### Step 2: Run Automated Data-Quality Validation
```powershell
.\.venv\Scripts\python.exe -m src.data_validation
```

### Step 3: Run Data Cleaning & Generate EDA Figures (`reports/figures/`)
```powershell
.\.venv\Scripts\python.exe -m src.exploratory_analysis
```

### Step 4: Train Models, Tune Hyperparameters, and Evaluate on Untouched Test Set
```powershell
.\.venv\Scripts\python.exe -m src.evaluate
```

### Step 5: Test Single-Profile Inference from CLI
```powershell
.\.venv\Scripts\python.exe -m src.predict
```

### Step 6: Execute or Open the Complete Jupyter Notebook
```powershell
# Launch Jupyter Notebook / Lab interactively:
.\.venv\Scripts\jupyter.exe notebook notebooks/01_complete_ml_pipeline.ipynb
```

### Step 7: Launch the Interactive Streamlit Web Application
```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

### Step 8: Run the Automated Pytest Suite
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## 8. Actual Evaluation Results Summary (`N = 1,000` Untouched Test Set)

| Model | Best Hyperparameters | Mean CV F1 | Mean CV ROC-AUC | Test Accuracy | Test Precision | Test Recall | Test F1-Score | Test ROC-AUC | Training Time (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Dummy Prior)** | `{'strategy': 'prior'}` | `0.6711` | `0.5000` | `0.5050` | `0.5050` | `1.0000` | `0.6711` | `0.5000` | `0.741` |
| **Logistic Regression (Default)** | `{'C': 1.0, 'penalty': 'l2', 'class_weight': None, 'solver': 'lbfgs'}` | `0.7649` | `0.8397` | `0.7590` | `0.7538` | `0.7762` | `0.7649` | `0.8456` | `0.781` |
| **Logistic Regression (Tuned)** | `{'C': 0.05, 'class_weight': None, 'solver': 'lbfgs'}` | **`0.7658`** | **`0.8405`** | **`0.7620`** | **`0.7572`** | `0.7782` | `0.7676` | `0.8453` | `4.337` |
| **Decision Tree (Default)** | `{'criterion': 'gini', 'max_depth': None, 'min_samples_leaf': 1, 'min_samples_split': 2}` | `0.6716` | `0.6682` | `0.6700` | `0.6636` | `0.7030` | `0.6827` | `0.6697` | `0.856` |
| **Decision Tree (Tuned)** | `{'criterion': 'gini', 'max_depth': 6, 'min_samples_leaf': 20, 'min_samples_split': 10}` | `0.7296` | `0.7864` | `0.7160` | `0.6977` | `0.7723` | `0.7331` | `0.7866` | `32.425` |
| **Random Forest (Default)** | `{'n_estimators': 100, 'max_depth': None, 'min_samples_leaf': 1, 'max_features': 'sqrt'}` | `0.7457` | `0.8231` | `0.7560` | `0.7524` | `0.7703` | `0.7613` | `0.8296` | `3.072` |
| **Random Forest (Tuned)** | `{'max_depth': 12, 'max_features': 'sqrt', 'min_samples_leaf': 6, 'min_samples_split': 14, 'n_estimators': 180}` | `0.7542` | `0.8314` | `0.7610` | `0.7481` | **`0.7941`** | **`0.7704`** | `0.8321` | `55.507` |

- **Selected Final Model (via 5-Fold Stratified CV F1-Score):** `Logistic Regression (Tuned)` (`CV F1 = 0.7658`, `Test F1 = 0.7676`, `Test ROC-AUC = 0.8453`), serialized at `models/final_pipeline.joblib`.

---

## 9. Outputs Generated

- **Datasets:** `data/raw/online_shopping_intention_synthetic.csv` (`5,045` rows), `data/processed/online_shopping_intention_clean.csv` (`5,000` rows).
- **Models & Metadata:** `models/final_pipeline.joblib`, `models/model_metadata.json`.
- **23 Visualizations (`reports/figures/`):**
  - `01_target_distribution.png` through `15_missing_and_duplicates_summary.png` plus `21_sale_event_vs_intention.png`, `22_product_novelty_vs_intention.png`, and `23_discount_band_vs_intention.png` (18 EDA figures)
  - `16_model_comparison_metrics.png`, `17_confusion_matrices.png`, `18_roc_curves.png`, `19_feature_importance_comparison.png`, `20_error_analysis_diagnostics.png` (5 Model Evaluation & Interpretation figures)
- **Reports & Logs:** `reports/final_report.md`, `reports/viva_questions.md`, `reports/presentation_outline.md`, `reports/model_comparison.csv`, `reports/experiment_log.csv`, `reports/error_analysis_summary.json`, `reports/feature_importance.csv`.

---

## 10. Known Limitations

1. **Synthetic Data Scope:** All records and labels are computer-simulated (`seed=42`); feature importance and performance metrics reflect recovery of the simulation rules rather than empirical consumer behavior.
2. **Irreducible Stochastic Noise:** Target labels include Gaussian logistic noise ($\sigma = 0.95$) and Bernoulli sampling, creating natural class overlap near $P(\text{High}) \approx 0.50$.
3. **Cross-Sectional Representation:** Browsing habits are summarized at the customer profile level rather than modeled as sequential clickstream time series.

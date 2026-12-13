# Synthetic Dataset Documentation & Data Dictionary

## 1. Synthetic Dataset Disclosure

> **IMPORTANT DISCLOSURE:**
> All observations and target labels in `data/raw/online_shopping_intention_synthetic.csv` and `data/processed/online_shopping_intention_clean.csv` are **100% synthetic**. They were generated programmatically using `src/generate_synthetic_data.py` with a fixed random seed (`RANDOM_SEED = 42`). None of the records represent real customers, real survey participants, or empirical commercial transaction logs. The dataset is designed specifically to demonstrate an end-to-end, leakage-free Machine Learning pipeline for the course **ECSCI24302 – Machine Learning Essentials**.

---

## 2. Dataset Files Overview

| File Path | Rows | Columns | Description |
| :--- | :---: | :---: | :--- |
| `data/raw/online_shopping_intention_synthetic.csv` | `5,045` | `27` | Raw generated dataset containing `5,000` unique base profiles (`SYN_CUST_00001`–`SYN_CUST_05000`), `45` deliberately appended exact duplicate rows, and controlled missing values (`NaN`) in 7 selected input columns. |
| `data/processed/online_shopping_intention_clean.csv` | `5,000` | `27` | Deduplicated and validated dataset containing the exact `5,000` unique customer profiles (`SYN_CUST_00001`–`SYN_CUST_05000`), with missing values imputed strictly using statistics fitted on the 80% stratified training partition to prevent test-set leakage. |

---

## 3. Complete Data Dictionary (27 Columns)

| # | Column Name | Functional Group | Variable Role | Data Type / Scale | Permitted Values / Range | Description |
| :-: | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `synthetic_customer_id` | Identifier | Identifier (Excluded from ML) | String (`object`) | `SYN_CUST_00001` to `SYN_CUST_05000` | Unique identifier assigned to each synthetic customer profile. Excluded from model training to prevent memorization/leakage. |
| 2 | `age` | Customer Characteristics | Input Feature | Numerical (Integer) | `18` to `75` years | Simulated age of the shopper in years. |
| 3 | `region_type` | Customer Characteristics | Input Feature | Categorical (Nominal) | `Metro`, `Urban`, `Semi-Urban`, `Rural` | Geographic settlement classification of the shopper's residence. |
| 4 | `preferred_device` | Customer Characteristics | Input Feature | Categorical (Nominal) | `Mobile`, `Desktop`, `Tablet` | Primary device used by the shopper for online browsing and purchasing. |
| 5 | `preferred_product_category` | Customer Characteristics | Input Feature | Categorical (Nominal) | `Electronics`, `Fashion & Apparel`, `Home & Kitchen`, `Beauty & Personal Care`, `Books & Media`, `Groceries & Daily Essentials` | Product vertical most frequently browsed by the shopper. |
| 6 | `shopping_frequency` | Shopping Habits | Input Feature | Categorical (Ordinal) | `Rarely` < `Monthly` < `Bi-Weekly` < `Weekly` | Typical self-reported or historical online shopping frequency. |
| 7 | `monthly_spending_band` | Shopping Habits | Input Feature | Categorical (Ordinal) | `Low (<₹4,000)` < `Moderate (₹4,000-₹12,000)` < `High (₹12,000-₹35,000)` < `Premium (>₹35,000)` | Typical monthly online expenditure bracket. |
| 8 | `previous_online_orders_90d` | Shopping Habits | Input Feature | Numerical (Integer Count) | `0` to `60` orders | Number of completed online orders over the preceding 90 days. |
| 9 | `sessions_last_30_days` | Shopping Habits | Input Feature | Numerical (Integer Count) | `1` to `120` sessions | Total store browsing sessions initiated in the last 30 days. |
| 10 | `average_session_duration_seconds` | Shopping Habits | Input Feature | Numerical (Continuous Float) | `20.0` to `2400.0` seconds | Mean duration (in seconds) spent per browsing session. |
| 11 | `pages_viewed_per_session` | Shopping Habits | Input Feature | Numerical (Continuous Float) | `1.0` to `50.0` pages | Mean number of product or catalog pages viewed per session. |
| 12 | `discount_sensitivity` | Customer Attitudes | Input Feature | Ordinal Rating (Integer) | `1` (Very Low) to `5` (Very High) | Degree to which price discounts and coupons influence purchasing decisions. |
| 13 | `review_influence` | Customer Attitudes | Input Feature | Ordinal Rating (Integer) | `1` (Very Low) to `5` (Very High) | Reliance on customer ratings and written reviews before buying. |
| 14 | `payment_trust` | Customer Attitudes | Input Feature | Ordinal Rating (Integer) | `1` (Very Low) to `5` (Very High) | Confidence in online payment security and checkout protection. |
| 15 | `delivery_reliability_importance` | Customer Attitudes | Input Feature | Ordinal Rating (Integer) | `1` (Very Low) to `5` (Very High) | Importance placed on accurate, on-time package delivery. |
| 16 | `return_policy_confidence` | Customer Attitudes | Input Feature | Ordinal Rating (Integer) | `1` (Very Low) to `5` (Very High) | Perceived ease and fairness of the platform's return/refund process. |
| 17 | `shipping_cost_sensitivity` | Customer Attitudes | Input Feature | Ordinal Rating (Integer) | `1` (Very Low) to `5` (Very High) | Sensitivity or aversion to additional shipping and handling fees. |
| 18 | `website_usability` | Customer Attitudes | Input Feature | Ordinal Rating (Integer) | `1` (Very Low) to `5` (Very High) | Satisfaction with website navigation speed, search, and layout clarity. |
| 19 | `payment_options_satisfaction` | Customer Attitudes | Input Feature | Ordinal Rating (Integer) | `1` (Very Low) to `5` (Very High) | Satisfaction with available payment methods (UPI, cards, wallets, COD). |
| 20 | `brand_loyalty` | Customer Attitudes | Input Feature | Ordinal Rating (Integer) | `1` (Very Low) to `5` (Very High) | Commitment to repurchasing from familiar brands or the platform. |
| 21 | `cart_abandonment_frequency` | Behaviour & Preferences | Input Feature | Categorical (Ordinal) | `Never` < `Rarely` < `Sometimes` < `Often` < `Always` | Historical tendency to leave items in the shopping cart without checking out. |
| 22 | `promotion_seen_in_session` | Behaviour & Preferences | Input Feature | Binary (`Yes`/`No`) | `No`, `Yes` | Whether the shopper encountered a targeted promotional banner/offer during the session. |
| 23 | `wishlist_usage` | Behaviour & Preferences | Input Feature | Binary (`Yes`/`No`) | `No`, `Yes` | Whether the shopper actively saves items to a wishlist or favorites list. |
| 24 | `sale_event_type` | Session Offer & Product Context | Input Feature | Categorical (Nominal) | `No Sale`, `Regular Discount`, `Flash Sale`, `Festival Sale` | Type of promotional sale active during the shopping session (known before checkout). |
| 25 | `discount_percent_offered` | Session Offer & Product Context | Input Feature | Numerical (Integer/Float) | `0` to `70` (%) | Price discount percentage offered on the browsed product (`0%` iff `sale_event_type == "No Sale"`, `> 0%` during any active sale). |
| 26 | `product_novelty` | Session Offer & Product Context | Input Feature | Categorical (Nominal) | `New Arrival`, `Regular Item`, `Clearance Item` | Lifecycle stage of the primary product browsed during the session. |
| 27 | `purchase_intention` | Target Variable | **Target Output** | Binary Class (`object`) | `Low`, `High` | **Primary target variable** indicating whether the shopper profile expresses `High` or `Low` purchase intention. |

---

## 4. Regenerating the Dataset

To regenerate the exact raw and cleaned datasets from scratch using the fixed random seed (`42`):

```bash
.\.venv\Scripts\python.exe -m src.generate_synthetic_data
.\.venv\Scripts\python.exe -m src.data_processing
```

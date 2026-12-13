# Synthetic Data Generation Methodology

## 1. Purpose and Explicit Disclosure

All records in this repository were generated via a deterministic computer simulation implemented in [`src/generate_synthetic_data.py`](../src/generate_synthetic_data.py). **No real consumers, human survey respondents, or commercial transaction logs were collected or used.**

The synthetic generator was engineered to fulfill two academic objectives for **ECSCI24302 – Machine Learning Essentials**:
1. Provide a realistic mixture of continuous, count, ordinal rating (1–5), ordinal categorical, nominal categorical, and binary features (`5,000` unique customer profiles) with documented inter-feature relationships.
2. Provide a non-trivial, probabilistic binary target (`purchase_intention` $\in \{\text{Low}, \text{High}\}$) driven by both linear main effects, nonlinear behavioral interactions, and irreducible stochastic noise, alongside controlled raw data imperfections (`45` duplicate records and `1.2%–1.8%` missing values in 7 input columns) to rigorously exercise data-cleaning and leakage-prevention pipelines.

---

## 2. Programmed Structural Assumptions Between Input Features

To mimic realistic domain structure, the simulation (`generate_base_synthetic_profiles` with `seed = 42`) generates features sequentially using explicit structural assumptions:

1. **Demographics and Device Selection (`age`, `region_type`, `preferred_device`, `preferred_product_category`):**
   - `age` is sampled from a shifted Gamma distribution ($\text{Gamma}(4.5, 6.2) + 18$) clipped to $[18, 74]$, producing a realistic adult online shopping age distribution.
   - `preferred_device` probabilities depend on `age`: younger cohorts ($<35$) have a higher probability of selecting `Mobile` ($0.68$), whereas older cohorts exhibit higher `Desktop` and `Tablet` usage.
2. **Shopping Habits (`shopping_frequency`, `monthly_spending_band`, `sessions_last_30_days`, `previous_online_orders_90d`):**
   - Urban and Metro profiles have a slightly higher baseline probability of `Bi-Weekly` and `Weekly` shopping frequency.
   - `monthly_spending_band` is positively associated with `shopping_frequency` and receives a positive shift when `preferred_product_category == "Electronics"`.
   - `sessions_last_30_days` is drawn from a Poisson process whose rate parameter increases monotonically with `shopping_frequency` (`Rarely`: $3.5$, `Monthly`: $8.5$, `Bi-Weekly`: $15.5$, `Weekly`: $25.0$).
   - `previous_online_orders_90d` is drawn from a Poisson distribution parameterized by `shopping_frequency`, `monthly_spending_band`, and `sessions_last_30_days`.
3. **Latent Attitude Factors (1–5 Rating Scales):**
   - Two independent standard normal latent variables are drawn per shopper: a **latent platform trust factor** ($Z_{\text{trust}} \sim \mathcal{N}(0,1)$) and a **latent price sensitivity factor** ($Z_{\text{price}} \sim \mathcal{N}(0,1)$).
   - `payment_trust`, `return_policy_confidence`, `website_usability`, `payment_options_satisfaction`, and `brand_loyalty` load positively on $Z_{\text{trust}}$ plus independent Gaussian noise, rounded and clipped to $\{1, 2, 3, 4, 5\}$.
   - `discount_sensitivity` and `shipping_cost_sensitivity` load positively on $Z_{\text{price}}$ plus independent noise.
   - `review_influence` and `delivery_reliability_importance` load moderately on both factors.
4. **Session Offer & Product Context (`sale_event_type`, `discount_percent_offered`, `product_novelty`):**
   - `sale_event_type` is sampled from `{No Sale: 0.50, Regular Discount: 0.22, Flash Sale: 0.10, Festival Sale: 0.18}` using a dedicated RNG stream (`seed + 202`).
   - `discount_percent_offered` is coupled to `sale_event_type` by a strict domain rule: exactly `0%` when `sale_event_type == "No Sale"`, and drawn uniformly within realistic ranges when a sale is active (`Regular Discount`: $5\text{–}25\%$, `Flash Sale`: $20\text{–}50\%$, `Festival Sale`: $15\text{–}60\%$).
   - `product_novelty` (`New Arrival`, `Regular Item`, `Clearance Item`) depends slightly on `sale_event_type`: `Clearance Item` is more frequent during active sales ($22\%$ vs. $10\%$), while `New Arrival` is slightly more frequent when no sale is active ($32\%$ vs. $22\%$).
5. **Browsing Depth and Cart Abandonment (`pages_viewed_per_session`, `average_session_duration_seconds`, `cart_abandonment_frequency`):**
   - `wishlist_usage` and `promotion_seen_in_session` are simulated via logistic probabilities that increase with `shopping_frequency` and `website_usability`; `promotion_seen_in_session` also receives a $+0.90$ log-odds boost when a sale event is active.
   - `pages_viewed_per_session` follows a Gamma distribution whose mean increases with `shopping_frequency`, `website_usability`, `wishlist_usage == "Yes"`, and `promotion_seen_in_session == "Yes"`.
   - `average_session_duration_seconds` scales linearly with `pages_viewed_per_session` (multiplied by a random page dwell time in $[24, 44]$ seconds) and a device multiplier (`Desktop`: $1.18\times$, `Tablet`: $1.10\times$, `Mobile`: $0.92\times$) plus Gaussian noise.
   - `cart_abandonment_frequency` (`Never` to `Always`) increases with `shipping_cost_sensitivity` and `discount_sensitivity`, and decreases with `return_policy_confidence` and `payment_trust`.

---

## 3. Probabilistic Target Construction (`purchase_intention`)

For each synthetic customer $i \in \{1, \dots, 5000\}$, an internal latent log-odds score $\eta_i$ is computed as the sum of an intercept ($-1.30$), additive linear effects, nonlinear interaction terms, and Gaussian noise:

$$\eta_i = -1.30 + L(\mathbf{x}_i) + I(\mathbf{x}_i) + \epsilon_i, \quad \epsilon_i \sim \mathcal{N}(0, 0.95^2)$$

1. **Additive Linear & Session-Offer Component $L(\mathbf{x}_i)$:**
   - Positive weights on `shopping_frequency`, `monthly_spending_band`, `previous_online_orders_90d`, `sessions_last_30_days`, `pages_viewed_per_session`, `average_session_duration_seconds`, `payment_trust`, `return_policy_confidence`, `website_usability`, `review_influence`, `brand_loyalty`, `payment_options_satisfaction`, `delivery_reliability_importance`, `promotion_seen_in_session == "Yes"`, and `wishlist_usage == "Yes"`.
   - Negative weights on `shipping_cost_sensitivity` and `cart_abandonment_frequency`.
   - **Sale & Product Context Effects:**
     - **Discount Effect (modulated by discount sensitivity):** $+0.025 \times \text{discount\_percent\_offered} \times (1 + 0.25 \times (\text{discount\_sensitivity} - 3))$.
     - **Sale Urgency Bonus:** $+0.25$ for `Flash Sale` and $+0.20$ for `Festival Sale`.
     - **Product Novelty Effect:** `New Arrival` adds $+0.15 + 0.20 \times (\text{brand\_loyalty} - 3)$ (brand-loyal shoppers respond strongly to new arrivals); `Clearance Item` adds $-0.10 + 0.25 \times \mathbb{I}(\text{discount\_sensitivity} \ge 4)$.
2. **Nonlinear Interaction Component $I(\mathbf{x}_i)$:**
   - **Promo–Discount Synergy:** $+0.58$ if `promotion_seen_in_session == "Yes"` and `discount_sensitivity >= 4` (else $-0.15$ when `discount_sensitivity >= 4` without a promotion).
   - **High-Trust Synergy:** $+0.42$ when both `payment_trust >= 4` and `return_policy_confidence >= 4`.
   - **High-Friction Penalty:** $-0.55$ when `cart_abandonment_frequency` $\in \{\text{Often}, \text{Always}\}$ and `shipping_cost_sensitivity >= 4`.
   - **Deep-Browsing Bonus:** $+0.38$ when `pages_viewed_per_session >= 9.0` and `average_session_duration_seconds >= 260.0`.
3. **Stochastic Sampling & Leakage Prevention:**
   - The probability of high intention is $p_i = \sigma(\eta_i) = \frac{1}{1 + e^{-\eta_i}}$.
   - The observed binary label is drawn via Bernoulli sampling: $Y_i = \text{"High"}$ if $U_i < p_i$ (where $U_i \sim \text{Uniform}(0,1)$), else $\text{"Low"}$.
   - **Crucially**, $\eta_i$, $p_i$, $\epsilon_i$, and the latent factors $Z_{\text{trust}}, Z_{\text{price}}$ are **discarded immediately** and never saved to any file or passed to any model.

---

## 4. Deliberate Raw-Data Imperfections (Missing Values & Duplicates)

To provide a realistic data-cleaning exercise in [`inject_raw_data_imperfections`](../src/generate_synthetic_data.py):

1. **Controlled Missing Values (`NaN`):**
   Missing values are injected at fixed rates into 7 input columns across the 5,000 base records:
   - `age`: $1.4\%$ ($70$ base records)
   - `average_session_duration_seconds`: $1.8\%$ ($90$ base records)
   - `pages_viewed_per_session`: $1.5\%$ ($75$ base records)
   - `review_influence`: $1.2\%$ ($60$ base records)
   - `website_usability`: $1.6\%$ ($80$ base records)
   - `preferred_device`: $1.3\%$ ($65$ base records)
   - `monthly_spending_band`: $1.5\%$ ($75$ base records)
   - *Note:* `synthetic_customer_id` and `purchase_intention` are kept $100\%$ complete and valid.
2. **Exact Duplicate Records (`45` rows):**
   - `45` rows are randomly sampled without replacement from the `5,000` base records (using `seed + 101`) and appended to the raw table, bringing the raw file (`data/raw/online_shopping_intention_synthetic.csv`) to **`5,045` rows**.
   - Deduplicating on exact rows / `synthetic_customer_id` deterministically recovers the exact **`5,000` unique base profiles**.

---

## 5. Methodological Limitations Created by Simulation Assumptions

1. **No External Empirical Validity:** Because the relationships were programmed, high feature importance in a trained model confirms that the algorithm recovered the simulation rules—not that those variables cause real-world purchasing decisions.
2. **Irreducible Bayes Error:** Because $\epsilon_i \sim \mathcal{N}(0, 0.95^2)$ and labels are Bernoulli draws, two identical customer profiles can receive different labels (`Low` vs. `High`). Consequently, no non-overfitting classifier can achieve $100\%$ test accuracy.
3. **Static Cross-Sectional Representation:** Browsing habits are summarized per profile rather than represented as time-stamped sequential clickstreams.

# Fair Price Checker — Bengaluru House Price Prediction

A clean, leak-free Linear Regression project that estimates Bengaluru house prices (in **lakhs of rupees**) from the Kaggle **Bengaluru House Price Data** (`Bengaluru_House_Data.csv`) and serves interactive estimates in a Streamlit web app.

> **Disclaimer:** Predictions are **estimates based on historical Kaggle listing data**, not live market appraisals or financial advice.

---

## 1. Problem Statement
Homebuyers often struggle to tell whether an asking price is low, fair, or overpriced. This project builds an interpretable regression model that:
- Predicts an estimated fair price (in lakhs of rupees) from `location`, `total_sqft`, `bhk`, and `bath`.
- Reports a **typical error range** derived from 5-fold cross-validation (`± CV MAE`).
- Classifies a user's asking price as **LOW**, **FAIR**, or **HIGH** relative to that range.

---

## 2. Project Structure
```text
Fair price checker/
├── preprocessing.py           # Parsers, custom sklearn transformers & leak-free Pipeline
├── train.py                   # Reproducible training, 5-fold CV, test evaluation, plots & export
├── app.py                     # Streamlit web app ("Fair Price Checker")
├── fair_price_checker.ipynb   # Thoroughly commented notebook (Stages 1–8)
├── requirements.txt           # Python dependencies
├── README.md                  # Documentation & results template
├── VIVA_GUIDE.md              # Likely viva questions with concise answers
└── (generated after running train.py or notebook with the CSV)
    ├── models/
    │   ├── fair_price_model.joblib
    │   └── model_metadata.json
    └── reports/
        ├── cv_results.csv
        ├── coefficients.csv
        └── figures/
```

---

## 3. Method & Leakage Prevention
1. **Inspection first:** Check shape, column types, missingness, duplicates, and `total_sqft` formats before cleaning.
2. **Deterministic row-level parsing (no leakage):**
   - Drop exact duplicate rows before splitting (prevents identical listings in both train and test).
   - Drop rows with missing or non-positive target `price`.
   - Extract `bhk` from `size` (e.g., `"2 BHK"` → `2`, `"4 Bedroom"` → `4`, `"1 RK"` → `1`).
   - Convert `total_sqft` to numeric square feet (plain numbers, midpoint of ranges like `"1000 - 1200"`, and unit conversions for `Sq. Meter`, `Sq. Yards`, `Perch`, `Acres`, `Cents`, `Guntha`, `Grounds`).
   - Normalize whitespace in `location`.
3. **80/20 Quantile-Stratified Split:** Split into training (80%) and untouched held-out test (20%) stratified by 5 price quantile bins.
4. **Training-only outlier removal:**
   - Domain sanity: remove `total_sqft / bhk < 300` and `bath > bhk + 2`.
   - Statistical filter: temporarily compute `price_per_sqft` inside each **CV training fold only** and remove rows outside `mean ± 1 std` per location.
   - `price_per_sqft` is **never** passed as a model input feature, and the **test set is never filtered by price**.
5. **Scikit-learn `Pipeline` (`preprocessing.py`):**
   - `location`: `SimpleImputer("Other")` → `RareLocationGrouper(min_count=10)` → `OneHotEncoder(handle_unknown="ignore")`
   - `total_sqft`, `bhk`, `bath`: `SimpleImputer("median")` → `HousingFeatureEngineer` (`sqft_per_bhk`, `bath_per_bhk`) → `StandardScaler()`
6. **Model comparison (5-fold CV on training data):**
   - Baseline: `DummyRegressor(strategy="mean")`
   - `LinearRegression` (raw without/with PPS filter, and `log1p`)
   - `Ridge` (tuned `alpha`, raw vs `log1p`)
   - `Lasso` (tuned `alpha`, raw vs `log1p`)
   - Log-transformed models are evaluated *after* converting predictions back to lakhs via `expm1` (clipped safely to avoid float64 overflow).
7. **Single test evaluation & interpretation:** Evaluate the winning CV model **once** on the untouched 20% test set, inspect residuals and tier-wise errors, and interpret coefficients without claiming causation.

---

## 4. Results (Actual Verified Run on `Bengaluru_House_Data.csv`)

- **Raw dataset:** `13,320` rows × `9` columns
- **Exact duplicates removed (pre-split):** `529` rows (`12,791` prepared)
- **Target-free residential scope filter (input features only, zero `price` used):** removed `73` missing core features, `53` outside `300–10,000 sq ft` (e.g., `1 sq ft` typos and `30 Acres` = `1,306,800 sq ft` farmland plots), `731` outside `300–3,000 sq ft/BHK`, and `8` with `bath > bhk + 2` → **`11,926` residential rows** (`9,540` train / `2,386` untouched test)
- **Known frequent locations (≥ 10 training listings):** `202` neighborhoods (others grouped into `"Other"`)

| Metric | Baseline (Mean) | Best Model (5-Fold CV) | Best Model (Untouched Test Set) |
| :--- | :---: | :---: | :---: |
| Selected Model | `DummyRegressor(mean)` | `Ridge(alpha=5.0) [raw, no PPS]` | `Ridge(alpha=5.0) [raw, no PPS]` |
| MAE (lakhs) | `₹74.26` | `₹39.48 ± 0.70` | **`₹37.69`** |
| RMSE (lakhs) | `₹144.06` | `₹92.71 ± 2.60` | **`₹77.76`** |
| R² | `-0.0002` | `0.5783 ± 0.0681` | **`0.5636`** |

### Key Modeling Findings
- **Log-target (`log1p(price)`) tradeoff:** Adding `log1p_sqft` prevented exponential blow-up on large homes. The lowest CV **MAE** model was `Ridge(alpha=1.0) [log1p, no PPS]` (`MAE = ₹35.52 L`), but `Ridge(alpha=5.0) [raw, no PPS]` won on CV **RMSE** (`₹92.71 L` vs `₹101.09 L`) and **R²** (`0.5783` vs `0.4955`). Because RMSE penalizes large squared misses on high-value listings more heavily, the raw-target Ridge model was selected.
- **Why R² is ~0.56 (honest limitation):** With only 4 inputs (`location`, `total_sqft`, `bhk`, `bath`), a linear model cannot capture building age, builder reputation, floor, metro proximity, parking, furnishing, or sale year—so ~44% of price variance remains unexplained.
- **Top price-raising factors (standardized / OHE):** `Malleshwaram (+₹159.9 L)`, `total_sqft (+₹142.6 L / SD)`, `Rajaji Nagar (+₹124.8 L)`, `Indira Nagar (+₹122.1 L)`, `Benson Town (+₹100.5 L)`.
- **Top price-lowering factors:** `Chikka Tirupathi (-₹79.6 L)`, `Old Madras Road (-₹43.4 L)`, `Munnekollal (-₹42.5 L)`, `Iblur Village (-₹34.5 L)`.

*(All raw numbers and plots are saved in `models/model_metadata.json`, `reports/cv_results.csv`, `reports/coefficients.csv`, and `reports/figures/`.)*

---

## 5. Limitations
- **Outdated asking prices:** Dataset reflects historical Kaggle listing prices, not verified final sale deeds or current Bengaluru market rates.
- **Missing real-world drivers:** No building age, floor number, builder reputation, exact street, metro distance, parking, facing, or furnishing details.
- **Linear assumptions:** Linear regression struggles with non-linear luxury pricing and extreme extrapolation outside the training range.
- **Multicollinearity:** `total_sqft`, `bhk`, `bath`, `sqft_per_bhk`, and `bath_per_bhk` are correlated, so individual coefficients should not be read as causal effects.
- **Rare locations:** Neighborhoods with fewer than 10 training listings are collapsed into `"Other"`, which averages over diverse areas.

---

## 6. How to Run

1. **Download the dataset** from Kaggle (*Bengaluru House Price Data*) and save `Bengaluru_House_Data.csv` in this folder.
2. **Activate the virtual environment & install dependencies** (PowerShell):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
3. **Train the model & generate figures** (choose either option):
   - Script (recommended for quick reproducible runs):
     ```powershell
     python train.py
     ```
   - Interactive Notebook: open `fair_price_checker.ipynb` in Jupyter/VS Code and click **Run All**.
4. **Launch the Streamlit app**:
   ```powershell
   streamlit run app.py
   ```
   Open the local URL shown in the terminal (usually `http://localhost:8501`).

---

## 7. Viva Preparation
See [VIVA_GUIDE.md](VIVA_GUIDE.md) for concise, exam-ready viva questions and answers.

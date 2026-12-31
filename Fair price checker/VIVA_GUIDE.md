# Likely Viva Questions & Answers — Fair Price Checker

### 1. Why did you NOT use `price_per_sqft` as a model input feature?
Because `price_per_sqft = price / total_sqft`. Using it to predict `price` causes **target leakage**—at real prediction time, you don't know `price` yet, so the model would look artificially accurate during training and completely fail in real life. We only use it temporarily inside the **training folds** to flag unrealistic outliers.

### 2. Why did you split the data before imputation, encoding, scaling, and outlier filtering?
If you compute medians, rare-location lists, means/standard deviations, or outlier thresholds on the full dataset, information from the test set **leaks** into training. That produces overly optimistic test scores. Putting every learned step inside a scikit-learn `Pipeline` and filtering outliers only inside each training fold guarantees an honest evaluation.

### 3. Why didn't you remove outliers from the test set using `price_per_sqft`?
In real-world deployment you cannot reject a difficult house just because its true price is unusual (you don't know the price beforehand!). Dropping test rows using the target price artificially inflates R² and hides real failure modes. We keep the test set untouched and report a separate diagnostic slice for typical layouts (`sqft/BHK ≥ 300`, `bath ≤ BHK + 2`) only for error analysis.

### 4. Why did you drop exact duplicate rows before splitting?
If identical listings remain in the dataset, one copy can land in `X_train` and another in `X_test`. The model then gets rewarded for memorizing that listing instead of generalizing.

### 5. How did you handle messy `size` and `total_sqft` values?
- `size`: extracted the leading number with regex (`"2 BHK"` → `2`, `"4 Bedroom"` → `4`, `"1 RK"` → `1`).
- `total_sqft`: parsed plain numbers directly, averaged ranges (`"1000 - 1200"` → `1100`), converted known units (`Sq. Meter`, `Sq. Yards`, `Perch`, `Acres`, `Cents`, `Guntha`, `Grounds`) to square feet, and turned unparseable strings into `NaN` (imputed with the training median).

### 6. Why did you group rare locations into `"Other"`?
One-hot encoding hundreds of locations that appear only 1–5 times creates sparse, noisy columns that overfit. Grouping locations with fewer than 10 **training** listings into `"Other"` reduces overfitting and handles unseen locations cleanly during inference.

### 7. What is the difference between Linear Regression, Ridge, and Lasso?
- **Linear Regression (OLS):** minimizes squared error with no penalty; coefficients can blow up under multicollinearity.
- **Ridge (L2 penalty):** adds `α Σw²`, shrinking correlated coefficients smoothly toward zero (keeps all features).
- **Lasso (L1 penalty):** adds `α Σ|w|`, shrinking weak coefficients all the way to **exactly zero** (acts as feature selection).

### 8. Why did you test `log1p(price)` and compare metrics back in lakhs?
House prices are heavily right-skewed. Training on `log1p(price)` can reduce the pull of extreme luxury homes and stabilize residual variance. However, comparing log-space RMSE to raw-space RMSE is meaningless—so we apply `expm1` to bring predictions back to **lakhs** before computing MAE, RMSE, and R², and keep the log transform only if it wins in 5-fold cross-validation.

### 9. What is the difference between MAE, RMSE, and R²?
- **MAE (Mean Absolute Error):** average absolute error in lakhs; easy to interpret and robust to single huge outliers. (We use `± CV MAE` for the Streamlit app's typical error range.)
- **RMSE (Root Mean Squared Error):** square root of average squared error in lakhs; penalizes large errors much more heavily than MAE.
- **R² (Coefficient of Determination):** fraction of variance in price explained compared to always predicting the mean (`0` = same as mean baseline, `1` = perfect, negative = worse than mean).

### 10. Why don't regression coefficients prove cause and effect?
Because listings are **observational data**, not controlled experiments. There are **confounding variables** we don't have (builder reputation, age, floor, metro distance, furnishing) and **multicollinearity** (`total_sqft`, `bhk`, `bath` move together). A high coefficient on `bath` means bathrooms *correlate* with pricier homes, not that adding a bathroom causes that exact price jump.

### 11. Why did you build custom transformers (`RareLocationGrouper`, `HousingFeatureEngineer`) in `preprocessing.py` instead of directly inside the notebook?
When `joblib.dump()` saves a custom class defined inside a notebook's `__main__` namespace, loading it later inside `streamlit run app.py` fails with an `AttributeError`. Putting them in a dedicated importable module makes serialization safe and lets the notebook, `train.py`, and `app.py` share one single source of truth.

### 12. If the accuracy is modest, why does that happen and how would you improve it?
Linear models with only 4 inputs (`location`, `total_sqft`, `bhk`, `bath`) miss major real-world price drivers (age, builder, floor, amenities, exact micro-location, sale year) and cannot capture non-linear interactions automatically. Improvements: gather richer features, try interaction terms or splines, and compare regularized linear models against tree-based models (Random Forest, Gradient Boosting / XGBoost) using the exact same CV split.

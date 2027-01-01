"""Reusable preprocessing helpers, custom scikit-learn transformers, and pipeline builder.

This module is shared by:
- fair_price_checker.ipynb (exploration, training, diagnostics)
- train.py (reproducible training and model export)
- app.py (Streamlit "Fair Price Checker" inference)

Keeping custom transformers in a dedicated module (instead of __main__) ensures
joblib.dump() and joblib.load() work reliably across notebooks, scripts, and Streamlit.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Exact raw input columns used by the final deployable model.
# Note: price_per_sqft is intentionally NOT in this list (it depends on the target price).
RAW_FEATURE_COLUMNS = ["location", "total_sqft", "bhk", "bath"]
NUMERIC_BASE_COLUMNS = ["total_sqft", "bhk", "bath"]
LOCATION_COLUMN = ["location"]

# Unit conversion factors to square feet.
SQFT_UNIT_FACTORS = [
    (re.compile(r"^\s*(\d+(?:\.\d+)?)\s*sq\.?\s*meters?\s*$", re.IGNORECASE), 10.7639),
    (re.compile(r"^\s*(\d+(?:\.\d+)?)\s*sq\.?\s*m\s*$", re.IGNORECASE), 10.7639),
    (re.compile(r"^\s*(\d+(?:\.\d+)?)\s*sq\.?\s*yards?\s*$", re.IGNORECASE), 9.0),
    (re.compile(r"^\s*(\d+(?:\.\d+)?)\s*sq\.?\s*yd\s*$", re.IGNORECASE), 9.0),
    (re.compile(r"^\s*(\d+(?:\.\d+)?)\s*perch(?:es)?\s*$", re.IGNORECASE), 272.25),
    (re.compile(r"^\s*(\d+(?:\.\d+)?)\s*acres?\s*$", re.IGNORECASE), 43560.0),
    (re.compile(r"^\s*(\d+(?:\.\d+)?)\s*cents?\s*$", re.IGNORECASE), 435.6),
    (re.compile(r"^\s*(\d+(?:\.\d+)?)\s*gunthas?\s*$", re.IGNORECASE), 1089.0),
    (re.compile(r"^\s*(\d+(?:\.\d+)?)\s*grounds?\s*$", re.IGNORECASE), 2400.0),
]

RANGE_PATTERN = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)\s*$")
LEADING_NUMBER_PATTERN = re.compile(r"^\s*(\d+(?:\.\d+)?)")


def safe_expm1(values: np.ndarray) -> np.ndarray:
    """Inverse of log1p with clipping to prevent float64 overflow on extreme extrapolation."""
    clipped = np.clip(values, a_min=-5.0, a_max=15.0)
    return np.expm1(clipped)


def parse_size_to_bhk(value: Any) -> float:
    """Extract numeric bedroom count (BHK) from strings like '2 BHK', '4 Bedroom', '1 RK'."""
    if pd.isna(value):
        return np.nan
    text = str(value).strip()
    if not text:
        return np.nan
    match = LEADING_NUMBER_PATTERN.match(text)
    if not match:
        return np.nan
    bhk = float(match.group(1))
    return bhk if bhk > 0 else np.nan


def detect_sqft_format(value: Any) -> str:
    """Classify a raw total_sqft entry for auditing data quality before modeling."""
    if pd.isna(value):
        return "missing"
    text = str(value).replace(",", "").strip()
    if not text:
        return "missing"
    try:
        num = float(text)
        return "plain_number" if num > 0 else "non_positive"
    except ValueError:
        pass
    if RANGE_PATTERN.match(text):
        return "range"
    for pattern, _ in SQFT_UNIT_FACTORS:
        if pattern.match(text):
            return "unit_converted"
    return "unparseable"


def convert_sqft_to_num(value: Any) -> float:
    """Convert raw total_sqft values (numbers, ranges like '1000 - 1200', or units) to sq ft."""
    if pd.isna(value):
        return np.nan
    text = str(value).replace(",", "").strip()
    if not text:
        return np.nan

    # Case 1: plain number
    try:
        num = float(text)
        return num if num > 0 else np.nan
    except ValueError:
        pass

    # Case 2: range like "1000 - 1200" -> midpoint average
    range_match = RANGE_PATTERN.match(text)
    if range_match:
        low = float(range_match.group(1))
        high = float(range_match.group(2))
        avg = (low + high) / 2.0
        return avg if avg > 0 else np.nan

    # Case 3: known area units -> convert to square feet
    for pattern, factor in SQFT_UNIT_FACTORS:
        match = pattern.match(text)
        if match:
            val = float(match.group(1)) * factor
            return val if val > 0 else np.nan

    # Unknown format -> NaN (handled safely by training-only imputation)
    return np.nan


def clean_location_text(value: Any) -> Any:
    """Normalize whitespace in location strings without dropping missing values."""
    if pd.isna(value):
        return np.nan
    cleaned = " ".join(str(value).strip().split())
    return cleaned if cleaned else np.nan


def prepare_base_dataframe(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Apply deterministic, row-level parsing and basic validity checks (no data leakage).

    Why this is leak-free:
    - Parsing 'size' -> 'bhk', 'total_sqft' -> numeric, and trimming whitespace depend
      only on the individual row, never on statistics from other rows or the test set.
    - Removing exact duplicates before splitting prevents the same listing from appearing
      in both train and test.
    - Dropping rows with missing/non-positive target 'price' is required for supervised learning.
    """
    required_cols = {"location", "size", "total_sqft", "bath", "price"}
    missing_cols = sorted(required_cols - set(df_raw.columns))
    if missing_cols:
        raise ValueError(
            f"Dataset is missing required columns: {missing_cols}. "
            f"Found columns: {list(df_raw.columns)}"
        )

    stats = {"raw_rows": int(len(df_raw))}

    df = df_raw.copy()
    before_dup = len(df)
    df = df.drop_duplicates().copy()
    stats["duplicates_removed"] = int(before_dup - len(df))

    # Keep only valid target rows
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    before_price = len(df)
    df = df.loc[df["price"].notna() & (df["price"] > 0)].copy()
    stats["invalid_price_removed"] = int(before_price - len(df))

    # Row-level deterministic parsing
    df["location"] = df["location"].map(clean_location_text)
    df["bhk"] = df["size"].map(parse_size_to_bhk)
    df["total_sqft"] = df["total_sqft"].map(convert_sqft_to_num)
    df["bath"] = pd.to_numeric(df["bath"], errors="coerce")

    if "balcony" in df.columns:
        df["balcony"] = pd.to_numeric(df["balcony"], errors="coerce")

    stats["prepared_rows"] = int(len(df))
    return df, stats


def filter_training_outliers(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    min_sqft_per_bhk: float = 300.0,
    max_extra_baths: float = 2.0,
    use_pps_filter: bool = True,
    min_location_count_for_pps: int = 10,
    pps_std_multiplier: float = 1.0,
) -> tuple[pd.DataFrame, pd.Series, dict[str, int]]:
    """Remove unrealistic and statistically extreme rows from TRAINING DATA ONLY.

    Never call this on validation or test sets! price_per_sqft is computed on a local
    temporary Series solely to flag implausible training listings, and is never added
    to X_train as a model input feature.
    """
    X = X_train.copy()
    y = y_train.copy()
    stats = {"input_rows": int(len(X))}

    # 1. Domain sanity check: unrealistic tiny area per bedroom (e.g., < 300 sq ft per BHK)
    sqft = pd.to_numeric(X["total_sqft"], errors="coerce")
    bhk = pd.to_numeric(X["bhk"], errors="coerce")
    bath = pd.to_numeric(X["bath"], errors="coerce")

    keep_non_negative = (
        (sqft.isna() | (sqft > 0))
        & (bhk.isna() | (bhk > 0))
        & (bath.isna() | (bath > 0))
    )
    stats["non_positive_removed"] = int((~keep_non_negative).sum())
    X = X.loc[keep_non_negative].copy()
    y = y.loc[keep_non_negative].copy()

    # Re-align series after filtering
    sqft = pd.to_numeric(X["total_sqft"], errors="coerce")
    bhk = pd.to_numeric(X["bhk"], errors="coerce")
    bath = pd.to_numeric(X["bath"], errors="coerce")

    keep_sqft_bhk = sqft.isna() | bhk.isna() | ((sqft / bhk) >= min_sqft_per_bhk)
    stats["small_sqft_per_bhk_removed"] = int((~keep_sqft_bhk).sum())
    X = X.loc[keep_sqft_bhk].copy()
    y = y.loc[keep_sqft_bhk].copy()

    # 2. Domain sanity check: far more bathrooms than bedrooms (bath > bhk + 2)
    bhk = pd.to_numeric(X["bhk"], errors="coerce")
    bath = pd.to_numeric(X["bath"], errors="coerce")
    keep_bath = bath.isna() | bhk.isna() | (bath <= (bhk + max_extra_baths))
    stats["excess_bath_removed"] = int((~keep_bath).sum())
    X = X.loc[keep_bath].copy()
    y = y.loc[keep_bath].copy()

    # 3. Statistical outlier check using price_per_sqft (local Series ONLY, never a feature!)
    stats["pps_outliers_removed"] = 0
    if use_pps_filter and len(X) > 0:
        sqft = pd.to_numeric(X["total_sqft"], errors="coerce")
        loc_filled = X["location"].fillna("Other").map(lambda v: clean_location_text(v) or "Other")
        loc_counts = loc_filled.value_counts()
        grouped_loc = loc_filled.where(loc_counts.reindex(loc_filled).to_numpy() >= min_location_count_for_pps, "Other")

        # Temporary price per sq ft in rupees / sq ft (1 lakh = 100,000 INR)
        temp_pps = (y * 100_000.0) / sqft
        valid_pps_mask = temp_pps.notna() & np.isfinite(temp_pps)

        keep_pps = pd.Series(True, index=X.index)
        temp_df = pd.DataFrame(
            {"loc": grouped_loc, "pps": temp_pps},
            index=X.index,
        )

        for _, group in temp_df.loc[valid_pps_mask].groupby("loc"):
            if len(group) < 2:
                continue
            mean_val = group["pps"].mean()
            std_val = group["pps"].std()
            if pd.isna(std_val) or std_val == 0:
                continue
            low = mean_val - pps_std_multiplier * std_val
            high = mean_val + pps_std_multiplier * std_val
            in_band = (group["pps"] >= low) & (group["pps"] <= high)
            keep_pps.loc[group.index] = in_band

        stats["pps_outliers_removed"] = int((~keep_pps).sum())
        X = X.loc[keep_pps].copy()
        y = y.loc[keep_pps].copy()

    stats["output_rows"] = int(len(X))
    return X, y, stats


class RareLocationGrouper(BaseEstimator, TransformerMixin):
    """Learn frequent location names from training data and map rare/unseen ones to 'Other'."""

    def __init__(self, min_count: int = 10, other_label: str = "Other"):
        self.min_count = min_count
        self.other_label = other_label

    def _to_1d_series(self, X: Any) -> pd.Series:
        if isinstance(X, pd.DataFrame):
            values = X.iloc[:, 0]
        else:
            arr = np.asarray(X, dtype=object)
            values = arr[:, 0] if arr.ndim == 2 else arr
        return pd.Series(values).map(lambda v: clean_location_text(v) if not pd.isna(v) else self.other_label)

    def fit(self, X: Any, y: Any = None) -> "RareLocationGrouper":
        series = self._to_1d_series(X)
        counts = series.value_counts()
        self.frequent_locations_ = set(counts.loc[counts >= self.min_count].index.tolist())
        # Keep a sorted list for UI dropdowns and metadata export
        self.known_locations_ = sorted(
            loc for loc in self.frequent_locations_ if loc != self.other_label
        )
        return self

    def transform(self, X: Any) -> np.ndarray:
        series = self._to_1d_series(X)
        mapped = series.map(lambda v: v if v in self.frequent_locations_ else self.other_label)
        return mapped.to_numpy(dtype=object).reshape(-1, 1)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.array(["location"], dtype=object)


def apply_residential_scope_filter(
    df: pd.DataFrame,
    min_total_sqft: float = 300.0,
    max_total_sqft: float = 10_000.0,
    min_sqft_per_bhk: float = 300.0,
    max_sqft_per_bhk: float = 3_000.0,
    max_extra_baths: float = 2.0,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Restrict dataset to valid residential house/apartment scope using INPUT FEATURES ONLY.

    Why this is leak-free:
    - Never reads the target 'price' or 'price_per_sqft'.
    - Removes impossible data-entry typos (e.g., 1 sq ft homes, 30-acre farmland plots
      converted to 1,306,800 sq ft) and out-of-scope listings so a residential linear
      model is evaluated honestly on actual homes.
    """
    work = df.copy()
    stats = {"input_rows": int(len(work))}

    sq = pd.to_numeric(work["total_sqft"], errors="coerce")
    bk = pd.to_numeric(work["bhk"], errors="coerce")
    ba = pd.to_numeric(work["bath"], errors="coerce")

    missing_core = sq.isna() | bk.isna() | ba.isna()
    stats["missing_core_features_removed"] = int(missing_core.sum())
    work = work.loc[~missing_core].copy()

    sq = pd.to_numeric(work["total_sqft"], errors="coerce")
    bk = pd.to_numeric(work["bhk"], errors="coerce")
    ba = pd.to_numeric(work["bath"], errors="coerce")

    non_pos = (sq <= 0) | (bk <= 0) | (ba <= 0)
    stats["non_positive_removed"] = int(non_pos.sum())
    work = work.loc[~non_pos].copy()

    sq = pd.to_numeric(work["total_sqft"], errors="coerce")
    bk = pd.to_numeric(work["bhk"], errors="coerce")
    ba = pd.to_numeric(work["bath"], errors="coerce")

    out_of_area_bounds = (sq < min_total_sqft) | (sq > max_total_sqft)
    stats["area_out_of_bounds_removed"] = int(out_of_area_bounds.sum())
    work = work.loc[~out_of_area_bounds].copy()

    sq = pd.to_numeric(work["total_sqft"], errors="coerce")
    bk = pd.to_numeric(work["bhk"], errors="coerce")
    ba = pd.to_numeric(work["bath"], errors="coerce")

    bad_sqft_bhk = ((sq / bk) < min_sqft_per_bhk) | ((sq / bk) > max_sqft_per_bhk)
    stats["sqft_per_bhk_removed"] = int(bad_sqft_bhk.sum())
    work = work.loc[~bad_sqft_bhk].copy()

    bk = pd.to_numeric(work["bhk"], errors="coerce")
    ba = pd.to_numeric(work["bath"], errors="coerce")
    excess_bath = ba > (bk + max_extra_baths)
    stats["excess_bath_removed"] = int(excess_bath.sum())
    work = work.loc[~excess_bath].copy()

    stats["output_rows"] = int(len(work))
    return work, stats


class HousingFeatureEngineer(BaseEstimator, TransformerMixin):
    """Create non-leaky physical ratio and log-area features from [total_sqft, bhk, bath].

    Output column order:
    ['total_sqft', 'log1p_sqft', 'bhk', 'bath', 'sqft_per_bhk', 'bath_per_bhk']

    Adding log1p_sqft lets a log1p(price) linear model learn a power-law relationship
    (price ∝ sqft^a) instead of exploding exponentially on larger homes.
    """

    def fit(self, X: Any, y: Any = None) -> "HousingFeatureEngineer":
        return self

    def transform(self, X: Any) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 3)
        total_sqft = arr[:, 0]
        bhk = arr[:, 1]
        bath = arr[:, 2]

        safe_sqft = np.maximum(total_sqft, 0.0)
        log1p_sqft = np.log1p(safe_sqft)
        safe_bhk = np.maximum(bhk, 1.0)
        sqft_per_bhk = total_sqft / safe_bhk
        bath_per_bhk = bath / safe_bhk

        return np.column_stack([total_sqft, log1p_sqft, bhk, bath, sqft_per_bhk, bath_per_bhk])

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.array(
            ["total_sqft", "log1p_sqft", "bhk", "bath", "sqft_per_bhk", "bath_per_bhk"],
            dtype=object,
        )


def build_model_pipeline(
    regressor: BaseEstimator,
    min_location_count: int = 10,
    use_log_target: bool = False,
) -> BaseEstimator:
    """Build the full leak-free scikit-learn Pipeline (plus optional log1p target transform)."""
    location_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Other")),
            ("rare_grouper", RareLocationGrouper(min_count=min_location_count, other_label="Other")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
        ]
    )

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("feature_engineer", HousingFeatureEngineer()),
            ("scaler", StandardScaler()),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("location", location_pipe, LOCATION_COLUMN),
            ("numeric", numeric_pipe, NUMERIC_BASE_COLUMNS),
        ],
        remainder="drop",
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", regressor),
        ]
    )

    if use_log_target:
        return TransformedTargetRegressor(
            regressor=pipeline,
            func=np.log1p,
            inverse_func=safe_expm1,
            check_inverse=False,
        )

    return pipeline

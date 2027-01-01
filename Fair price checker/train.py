"""End-to-end, leak-free training and evaluation script for Fair Price Checker.

Usage:
    python train.py

Requirements:
    - Place Kaggle's Bengaluru_House_Data.csv in this project folder.
    - Never fabricates data or metrics: exits cleanly with instructions if CSV is missing.

Outputs:
    - models/fair_price_model.joblib   (best fitted scikit-learn Pipeline)
    - models/model_metadata.json       (CV/test metrics, feature ranges, known locations)
    - reports/figures/*.png            (CV comparison, actual vs predicted, residuals, coefficients)
    - reports/cv_results.csv           (full cross-validation comparison table)
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend so script runs cleanly in terminals
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, train_test_split

from preprocessing import (
    RAW_FEATURE_COLUMNS,
    apply_residential_scope_filter,
    build_model_pipeline,
    filter_training_outliers,
    prepare_base_dataframe,
)

PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "Bengaluru_House_Data.csv"
MODELS_DIR = PROJECT_DIR / "models"
FIGURES_DIR = PROJECT_DIR / "reports" / "figures"
REPORTS_DIR = PROJECT_DIR / "reports"

RANDOM_STATE = 42
TEST_SIZE = 0.2
N_FOLDS = 5
MIN_LOCATION_COUNT = 10


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute regression metrics on the original target scale (lakhs of rupees)."""
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def cross_validate_candidate(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    regressor,
    use_log_target: bool,
    use_pps_filter: bool,
    kf: KFold,
) -> dict[str, float]:
    """Run leak-free K-fold CV where outlier filtering happens inside each training fold only."""
    fold_mae, fold_rmse, fold_r2 = [], [], []
    oof_preds = np.zeros(len(X_train), dtype=float)
    extreme_pred_count = 0

    for train_idx, val_idx in kf.split(X_train):
        X_tr = X_train.iloc[train_idx]
        y_tr = y_train.iloc[train_idx]
        X_val = X_train.iloc[val_idx]
        y_val = y_train.iloc[val_idx]

        # Filter unrealistic/outlier rows strictly inside the training fold
        X_tr_clean, y_tr_clean, _ = filter_training_outliers(
            X_tr,
            y_tr,
            use_pps_filter=use_pps_filter,
            min_location_count_for_pps=MIN_LOCATION_COUNT,
        )

        model = build_model_pipeline(
            regressor=regressor,
            min_location_count=MIN_LOCATION_COUNT,
            use_log_target=use_log_target,
        )
        model.fit(X_tr_clean, y_tr_clean)
        preds = model.predict(X_val)

        # Keep track of extreme extrapolations (> Rs 100 Cr = 10,000 lakhs)
        extreme_pred_count += int(np.sum(np.abs(preds) > 10_000))
        oof_preds[val_idx] = preds

        scores = evaluate_predictions(y_val.to_numpy(), preds)
        fold_mae.append(scores["mae"])
        fold_rmse.append(scores["rmse"])
        fold_r2.append(scores["r2"])

    return {
        "cv_mae_mean": float(np.mean(fold_mae)),
        "cv_mae_std": float(np.std(fold_mae)),
        "cv_rmse_mean": float(np.mean(fold_rmse)),
        "cv_rmse_std": float(np.std(fold_rmse)),
        "cv_r2_mean": float(np.mean(fold_r2)),
        "cv_r2_std": float(np.std(fold_r2)),
        "extreme_oof_preds": int(extreme_pred_count),
    }


def extract_coefficients(fitted_model) -> tuple[pd.DataFrame, bool]:
    """Extract linear coefficients and feature names from the fitted pipeline."""
    is_log_target = isinstance(fitted_model, TransformedTargetRegressor)
    pipe = fitted_model.regressor_ if is_log_target else fitted_model

    preprocessor = pipe.named_steps["preprocessor"]
    estimator = pipe.named_steps["model"]

    if not hasattr(estimator, "coef_"):
        return pd.DataFrame(), is_log_target

    feature_names = preprocessor.get_feature_names_out()
    coefs = np.ravel(estimator.coef_)

    coef_df = pd.DataFrame({"feature": feature_names, "coefficient": coefs})
    if is_log_target:
        # Exact percentage change in predicted price for a 1-unit feature change
        coef_df["approx_pct_change"] = (np.exp(np.clip(coef_df["coefficient"], -10, 10)) - 1.0) * 100.0
    coef_df["abs_coef"] = coef_df["coefficient"].abs()
    coef_df = coef_df.sort_values("coefficient", ascending=False).reset_index(drop=True)
    return coef_df, is_log_target


def save_plots(
    cv_df: pd.DataFrame,
    y_test: np.ndarray,
    y_pred_test: np.ndarray,
    coef_df: pd.DataFrame,
    is_log_target: bool,
    best_model_name: str,
) -> None:
    """Save clean, readable evaluation and interpretation figures to reports/figures/."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Cross-Validation RMSE comparison
    top_cv = cv_df.sort_values("cv_rmse_mean", ascending=True).head(12).copy()
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#2b8a3e" if name == best_model_name else "#4c72b0" for name in top_cv["model_name"]]
    ax.barh(top_cv["model_name"][::-1], top_cv["cv_rmse_mean"][::-1], xerr=top_cv["cv_rmse_std"][::-1], color=colors[::-1], capsize=3)
    ax.set_xlabel("5-Fold CV RMSE (lakhs of rupees) — lower is better")
    ax.set_title("Model Comparison (5-Fold CV on Training Data)")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "cv_model_comparison.png", dpi=150)
    plt.close(fig)

    # 2. Actual vs Predicted (full + zoomed to <= 500 lakhs)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, title, limit in [
        (axes[0], "Actual vs Predicted (Full Test Set)", None),
        (axes[1], "Actual vs Predicted (Zoomed: 0–500 Lakhs)", 500),
    ]:
        if limit is not None:
            mask = (y_test <= limit) & (np.abs(y_pred_test) <= limit)
            xt, yp = y_test[mask], y_pred_test[mask]
        else:
            xt, yp = y_test, y_pred_test
        ax.scatter(xt, yp, alpha=0.4, s=22, color="#1f77b4", edgecolors="none")
        min_v = min(float(np.min(xt)), float(np.min(yp))) if len(xt) else 0
        max_v = max(float(np.max(xt)), float(np.max(yp))) if len(xt) else 1
        ax.plot([min_v, max_v], [min_v, max_v], "--", color="#d62728", linewidth=1.8, label="Ideal (y = x)")
        ax.set_xlabel("Actual Price (lakhs)")
        ax.set_ylabel("Predicted Price (lakhs)")
        ax.set_title(title)
        ax.legend()
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "actual_vs_predicted.png", dpi=150)
    plt.close(fig)

    # 3. Residual diagnostics
    residuals = y_test - y_pred_test
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].scatter(y_pred_test, residuals, alpha=0.4, s=20, color="#ff7f0e", edgecolors="none")
    axes[0].axhline(0, linestyle="--", color="#333333", linewidth=1.5)
    axes[0].set_xlabel("Predicted Price (lakhs)")
    axes[0].set_ylabel("Residual: Actual − Predicted (lakhs)")
    axes[0].set_title("Residuals vs Predicted Price")

    # Trim extreme 1% tails for readable histogram visualization only
    low_q, high_q = np.quantile(residuals, [0.01, 0.99])
    clipped_res = residuals[(residuals >= low_q) & (residuals <= high_q)]
    axes[1].hist(clipped_res, bins=40, color="#4c72b0", edgecolor="white", alpha=0.85)
    axes[1].axvline(0, linestyle="--", color="#d62728", linewidth=1.5)
    axes[1].set_xlabel("Residual (lakhs, middle 98% shown)")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Residual Distribution")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "residuals_analysis.png", dpi=150)
    plt.close(fig)

    # 4. Top coefficients raising and lowering price
    if not coef_df.empty:
        top_pos = coef_df.head(12)
        top_neg = coef_df.tail(12).sort_values("coefficient", ascending=True)
        combined = pd.concat([top_neg, top_pos], ignore_index=True)

        fig, ax = plt.subplots(figsize=(10, 7))
        bar_colors = ["#c92a2a" if v < 0 else "#2b8a3e" for v in combined["coefficient"]]
        ax.barh(combined["feature"], combined["coefficient"], color=bar_colors)
        ax.axvline(0, color="#333333", linewidth=1.0)
        unit_label = "Log-price coefficient (standardized numeric / OHE location)" if is_log_target else "Coefficient in lakhs (standardized numeric / OHE location)"
        ax.set_xlabel(unit_label)
        ax.set_title(f"Top Factors Raising & Lowering Price — {best_model_name}")
        plt.tight_layout()
        fig.savefig(FIGURES_DIR / "top_coefficients.png", dpi=150)
        plt.close(fig)


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Missing dataset at: {DATA_PATH}\n"
            "Download Kaggle 'Bengaluru House Price Data' (Bengaluru_House_Data.csv), "
            "place it in the project root folder, and re-run: python train.py"
        )

    print(f"Loading dataset: {DATA_PATH}")
    df_raw = pd.read_csv(DATA_PATH)
    print(f"Raw shape: {df_raw.shape}")
    print(f"Columns: {list(df_raw.columns)}")

    df_prep, prep_stats = prepare_base_dataframe(df_raw)
    print("\n--- Deterministic Preparation Stats ---")
    for k, v in prep_stats.items():
        print(f"  {k}: {v}")

    # Target-free residential scope filter (NEVER reads price or price_per_sqft!)
    df_scoped, scope_stats = apply_residential_scope_filter(df_prep)
    print("\n--- Residential Domain Scope Filter (Target-Free, Input Features Only) ---")
    for k, v in scope_stats.items():
        print(f"  {k}: {v}")

    # Guarantee zero leakage: price_per_sqft is never a model input
    assert "price_per_sqft" not in RAW_FEATURE_COLUMNS
    X = df_scoped[RAW_FEATURE_COLUMNS].copy()
    y = df_scoped["price"].copy()

    # Quantile-stratified 80/20 split so train and test share similar price distributions
    price_bins = pd.qcut(y, q=5, labels=False, duplicates="drop")
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=price_bins,
    )
    print(f"\nSplit complete — Train: {len(X_train)} rows | Test (untouched): {len(X_test)} rows")

    # Build candidate models (Baseline + Linear Regression + Ridge + Lasso, raw vs log1p, PPS off/on)
    candidates = [
        ("Baseline (Mean)", DummyRegressor(strategy="mean"), False, False),
        ("LinearRegression [raw, no PPS]", LinearRegression(), False, False),
        ("LinearRegression [raw, PPS]", LinearRegression(), False, True),
        ("LinearRegression [log1p, no PPS]", LinearRegression(), True, False),
        ("LinearRegression [log1p, PPS]", LinearRegression(), True, True),
    ]

    for alpha in [0.1, 1.0, 5.0, 10.0, 50.0, 100.0]:
        candidates.append((f"Ridge(alpha={alpha}) [raw, no PPS]", Ridge(alpha=alpha), False, False))
        candidates.append((f"Ridge(alpha={alpha}) [raw, PPS]", Ridge(alpha=alpha), False, True))
        candidates.append((f"Ridge(alpha={alpha}) [log1p, no PPS]", Ridge(alpha=alpha), True, False))
        candidates.append((f"Ridge(alpha={alpha}) [log1p, PPS]", Ridge(alpha=alpha), True, True))

    for alpha in [0.001, 0.01, 0.05, 0.1, 0.5, 1.0]:
        candidates.append((f"Lasso(alpha={alpha}) [raw, no PPS]", Lasso(alpha=alpha, max_iter=15000, random_state=RANDOM_STATE), False, False))
        candidates.append((f"Lasso(alpha={alpha}) [raw, PPS]", Lasso(alpha=alpha, max_iter=15000, random_state=RANDOM_STATE), False, True))
        candidates.append((f"Lasso(alpha={alpha}) [log1p, no PPS]", Lasso(alpha=alpha, max_iter=15000, random_state=RANDOM_STATE), True, False))
        candidates.append((f"Lasso(alpha={alpha}) [log1p, PPS]", Lasso(alpha=alpha, max_iter=15000, random_state=RANDOM_STATE), True, True))

    print(f"\nRunning {N_FOLDS}-fold cross-validation across {len(candidates)} candidate configurations...")
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    cv_rows = []
    for name, reg, use_log, use_pps in candidates:
        scores = cross_validate_candidate(
            X_train=X_train,
            y_train=y_train,
            regressor=reg,
            use_log_target=use_log,
            use_pps_filter=use_pps,
            kf=kf,
        )
        cv_rows.append(
            {
                "model_name": name,
                "use_log_target": use_log,
                "use_pps_filter": use_pps,
                **scores,
            }
        )

    cv_df = pd.DataFrame(cv_rows).sort_values("cv_rmse_mean", ascending=True).reset_index(drop=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    cv_df.to_csv(REPORTS_DIR / "cv_results.csv", index=False)

    print("\n--- Top 10 Models by 5-Fold CV RMSE (lakhs) ---")
    print(cv_df.head(10)[["model_name", "cv_mae_mean", "cv_rmse_mean", "cv_rmse_std", "cv_r2_mean", "extreme_oof_preds"]].to_string(index=False))

    best_mae_row = cv_df.sort_values("cv_mae_mean", ascending=True).iloc[0]
    print(
        f"\nNote (MAE vs RMSE tradeoff): Lowest CV MAE model is '{best_mae_row['model_name']}' "
        f"(MAE={best_mae_row['cv_mae_mean']:.2f} L, RMSE={best_mae_row['cv_rmse_mean']:.2f} L, R²={best_mae_row['cv_r2_mean']:.4f})"
    )

    # Choose best model strictly from CV RMSE (excluding baseline only if a real model beats it — naturally handled)
    best_row = cv_df.iloc[0]
    best_name = str(best_row["model_name"])
    best_spec = next(c for c in candidates if c[0] == best_name)
    _, best_regressor, best_use_log, best_use_pps = best_spec

    print(f"\nSelected best model from CV: {best_name}")
    print(f"  CV MAE : {best_row['cv_mae_mean']:.2f} ± {best_row['cv_mae_std']:.2f} lakhs")
    print(f"  CV RMSE: {best_row['cv_rmse_mean']:.2f} ± {best_row['cv_rmse_std']:.2f} lakhs")
    print(f"  CV R²  : {best_row['cv_r2_mean']:.4f} ± {best_row['cv_r2_std']:.4f}")

    # Apply training-only outlier cleaning once on the full training set, then fit final pipeline
    X_train_clean, y_train_clean, train_filter_stats = filter_training_outliers(
        X_train,
        y_train,
        use_pps_filter=best_use_pps,
        min_location_count_for_pps=MIN_LOCATION_COUNT,
    )
    print("\n--- Training-Only Outlier Filtering Stats ---")
    for k, v in train_filter_stats.items():
        print(f"  {k}: {v}")

    final_model = build_model_pipeline(
        regressor=best_regressor,
        min_location_count=MIN_LOCATION_COUNT,
        use_log_target=best_use_log,
    )
    final_model.fit(X_train_clean, y_train_clean)

    # Single honest evaluation on the untouched 20% test set
    y_pred_test = final_model.predict(X_test)
    test_metrics = evaluate_predictions(y_test.to_numpy(), y_pred_test)
    print("\n--- Final Untouched Held-Out Test Set Evaluation ---")
    print(f"  Test MAE : {test_metrics['mae']:.2f} lakhs")
    print(f"  Test RMSE: {test_metrics['rmse']:.2f} lakhs")
    print(f"  Test R²  : {test_metrics['r2']:.4f}")

    # Sliced diagnostic (for understanding where the model fails — NOT used to replace the honest test score)
    sqft_test = pd.to_numeric(X_test["total_sqft"], errors="coerce")
    bhk_test = pd.to_numeric(X_test["bhk"], errors="coerce")
    bath_test = pd.to_numeric(X_test["bath"], errors="coerce")
    typical_mask = (
        sqft_test.notna()
        & bhk_test.notna()
        & bath_test.notna()
        & ((sqft_test / bhk_test) >= 300.0)
        & (bath_test <= (bhk_test + 2.0))
    )
    typical_metrics = evaluate_predictions(
        y_test.loc[typical_mask].to_numpy(),
        y_pred_test[typical_mask.to_numpy()],
    )
    print(
        f"\n  [Diagnostic slice: typical physical layout ({int(typical_mask.sum())}/{len(X_test)} test rows)] "
        f"MAE={typical_metrics['mae']:.2f} lakhs | RMSE={typical_metrics['rmse']:.2f} lakhs | R²={typical_metrics['r2']:.4f}"
    )

    # Extract coefficients & save plots
    coef_df, is_log_target = extract_coefficients(final_model)
    if not coef_df.empty:
        coef_df.to_csv(REPORTS_DIR / "coefficients.csv", index=False)

    save_plots(
        cv_df=cv_df,
        y_test=y_test.to_numpy(),
        y_pred_test=y_pred_test,
        coef_df=coef_df,
        is_log_target=is_log_target,
        best_model_name=best_name,
    )

    # Extract known locations and sane input bounds from training data for Streamlit UI
    pipe = final_model.regressor_ if is_log_target else final_model
    rare_grouper = pipe.named_steps["preprocessor"].named_transformers_["location"].named_steps["rare_grouper"]
    known_locations = list(rare_grouper.known_locations_)

    train_ranges = {}
    for col in ["total_sqft", "bhk", "bath"]:
        s = pd.to_numeric(X_train_clean[col], errors="coerce").dropna()
        train_ranges[col] = {
            "min": float(s.min()),
            "p01": float(s.quantile(0.01)),
            "median": float(s.median()),
            "p99": float(s.quantile(0.99)),
            "max": float(s.max()),
        }

    # Save model artifact and metadata
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "fair_price_model.joblib"
    joblib.dump(final_model, model_path)

    metadata = {
        "best_model_name": best_name,
        "use_log_target": bool(best_use_log),
        "use_pps_filter": bool(best_use_pps),
        "min_location_count": int(MIN_LOCATION_COUNT),
        "raw_rows": int(prep_stats["raw_rows"]),
        "duplicates_removed": int(prep_stats["duplicates_removed"]),
        "invalid_price_removed": int(prep_stats["invalid_price_removed"]),
        "scope_filter_stats": scope_stats,
        "train_rows_before_filter": int(len(X_train)),
        "train_rows_after_filter": int(len(X_train_clean)),
        "test_rows": int(len(X_test)),
        "train_filter_stats": train_filter_stats,
        "cv_metrics": {
            "mae_mean": float(best_row["cv_mae_mean"]),
            "mae_std": float(best_row["cv_mae_std"]),
            "rmse_mean": float(best_row["cv_rmse_mean"]),
            "rmse_std": float(best_row["cv_rmse_std"]),
            "r2_mean": float(best_row["cv_r2_mean"]),
            "r2_std": float(best_row["cv_r2_std"]),
        },
        "test_metrics": test_metrics,
        "typical_test_slice_metrics": {
            "rows": int(typical_mask.sum()),
            **typical_metrics,
        },
        "known_locations": known_locations,
        "train_ranges": train_ranges,
        "baseline_cv_rmse": float(
            cv_df.loc[cv_df["model_name"] == "Baseline (Mean)", "cv_rmse_mean"].iloc[0]
        ),
        "baseline_cv_mae": float(
            cv_df.loc[cv_df["model_name"] == "Baseline (Mean)", "cv_mae_mean"].iloc[0]
        ),
    }

    metadata_path = MODELS_DIR / "model_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"\nSaved model to   : {model_path}")
    print(f"Saved metadata to: {metadata_path}")
    print(f"Saved figures to : {FIGURES_DIR}")


if __name__ == "__main__":
    main()

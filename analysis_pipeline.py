"""
Data Preprocessing, EDA, and Model Training Pipeline.

Reads raw job data from SQLite, performs cleaning, feature engineering,
statistical analysis, and trains multiple ML models for salary prediction.

Generates:
  - cleaned_jobs table in SQLite
  - model_jobs table in SQLite
  - Visualization plots in notebooks/figures/
  - Model comparison results

Author: Phạm Hoàng Hải, Phạm Tiến Đạt
Course: ADY201m - FPT University
"""

import os
import re
import sqlite3
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.ensemble import (
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
plt.rcParams.update({
    "figure.figsize": (12, 6),
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
})

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "data" / "topcv.db"
FIG_DIR = BASE_DIR / "notebooks" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def load_raw_data() -> pd.DataFrame:
    """Load raw jobs from SQLite."""
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql("SELECT * FROM jobs", conn)
    conn.close()
    print(f"Loaded {len(df)} raw records.")
    return df


# ===================================================================
# STEP 1: DATA CLEANING & FEATURE ENGINEERING
# ===================================================================
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and engineer features from raw job data."""
    df = df.copy()

    # --- Basic cleaning ---
    df["job_title"] = df["job_title"].str.strip()
    df["company"] = df["company"].str.strip()
    df["job_city"] = df["job_city"].str.strip()

    # Rename for consistency
    df.rename(columns={
        "company": "company_name",
        "job_city": "work_location",
        "jd": "description",
        "yrs_of_exp_min": "exp_min",
        "yrs_of_exp_max": "exp_max",
    }, inplace=True)

    # --- Seniority extraction from title ---
    def detect_seniority(title: str) -> str:
        t = str(title).lower()
        if "intern" in t:
            return "Intern"
        if "junior" in t or "fresher" in t:
            return "Junior"
        if "senior" in t or "lead" in t or "principal" in t:
            return "Senior"
        if "manager" in t or "director" in t or "head" in t:
            return "Manager"
        return "Staff"

    df["seniority"] = df["job_title"].apply(detect_seniority)

    # --- JD length (proxy for job complexity) ---
    df["jd_length"] = df["description"].fillna("").str.len()

    # --- Salary midpoint ---
    df["salary_mid"] = (df["salary_min"].fillna(0) + df["salary_max"].fillna(0)) / 2

    # --- Experience missing flag ---
    df["exp_missing"] = df["exp_min"].isna().astype(int)

    # --- Fill missing experience ---
    df["exp_min"] = df["exp_min"].fillna(df["exp_min"].median())
    df["exp_max"] = df["exp_max"].fillna(df["exp_max"].median())

    # --- City one-hot encoding ---
    top_cities = df["work_location"].value_counts().head(6).index.tolist()
    for city in top_cities:
        df[f"city_{city}"] = (df["work_location"] == city).astype(int)

    # --- Seniority one-hot encoding ---
    for level in ["Intern", "Junior", "Staff", "Senior", "Manager"]:
        df[f"seniority_{level}"] = (df["seniority"] == level).astype(int)

    # --- Technology keyword extraction ---
    tech_keywords = ["python", "java", "react", ".net", "php", "node", "golang",
                     "flutter", "swift", "kotlin", "devops", "cloud", "data", "ai", "ml"]
    for kw in tech_keywords:
        df[f"tech_{kw}"] = df["job_title"].str.lower().str.contains(kw, na=False).astype(int)

    print(f"Cleaned data: {len(df)} records, {len(df.columns)} columns.")
    return df


def create_model_data(df: pd.DataFrame) -> pd.DataFrame:
    """Filter for modellable records (salary_max not null)."""
    model_df = df[df["salary_max"].notna() & (df["salary_max"] > 0)].copy()
    print(f"Model-ready data: {len(model_df)} records.")
    return model_df


# ===================================================================
# STEP 2: EDA & STATISTICAL ANALYSIS
# ===================================================================
def run_eda(df: pd.DataFrame, model_df: pd.DataFrame):
    """Comprehensive EDA with statistical insights."""

    # --- 2a: Dataset overview ---
    print("\n" + "=" * 60)
    print("DATASET OVERVIEW")
    print("=" * 60)
    print(f"  Total records: {len(df)}")
    print(f"  Features: {len(df.columns)}")
    print(f"  Missing salary_max: {df['salary_max'].isna().sum()} ({df['salary_max'].isna().mean():.1%})")
    print(f"  Unique companies: {df['company_name'].nunique()}")
    print(f"  Unique cities: {df['work_location'].nunique()}")

    # --- 2b: Salary distribution ---
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    valid_sal = model_df["salary_max"].dropna()
    axes[0].hist(valid_sal, bins=30, color="#3498db", edgecolor="white", alpha=0.8)
    axes[0].set_title("Phân phối Salary Max (triệu VND)")
    axes[0].set_xlabel("Mức lương tối đa")
    axes[0].set_ylabel("Số lượng")
    axes[0].axvline(valid_sal.mean(), color="red", linestyle="--", label=f"Mean={valid_sal.mean():.1f}")
    axes[0].axvline(valid_sal.median(), color="orange", linestyle="--", label=f"Median={valid_sal.median():.1f}")
    axes[0].legend()

    # Experience distribution
    valid_exp = model_df["exp_min"].dropna()
    axes[1].hist(valid_exp, bins=15, color="#2ecc71", edgecolor="white", alpha=0.8)
    axes[1].set_title("Phân phối Kinh Nghiệm Yêu Cầu (năm)")
    axes[1].set_xlabel("Số năm kinh nghiệm tối thiểu")
    axes[1].set_ylabel("Số lượng")

    # City distribution
    city_counts = df["work_location"].value_counts().head(8)
    axes[2].barh(city_counts.index, city_counts.values, color="#e74c3c", alpha=0.8)
    axes[2].set_title("Top Thành Phố Tuyển Dụng")
    axes[2].set_xlabel("Số lượng tin tuyển dụng")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "01_distributions.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: 01_distributions.png")

    # --- 2c: Salary by city ---
    fig, ax = plt.subplots(figsize=(12, 6))
    city_salary = model_df.groupby("work_location")["salary_max"].agg(["mean", "median", "count"])
    city_salary = city_salary[city_salary["count"] >= 5].sort_values("mean", ascending=True)
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(city_salary)))
    ax.barh(city_salary.index, city_salary["mean"], color=colors, edgecolor="white", alpha=0.9)
    for i, (_, row) in enumerate(city_salary.iterrows()):
        ax.text(row["mean"] + 0.5, i, f'{row["mean"]:.1f}M (n={int(row["count"])})',
                va="center", fontsize=10)
    ax.set_title("Mức Lương Trung Bình Theo Thành Phố")
    ax.set_xlabel("Salary Max trung bình (triệu VND)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "02_salary_by_city.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: 02_salary_by_city.png")

    # --- 2d: Salary by seniority ---
    fig, ax = plt.subplots(figsize=(10, 6))
    order = ["Intern", "Junior", "Staff", "Senior", "Manager"]
    existing_order = [s for s in order if s in model_df["seniority"].values]
    sns.boxplot(data=model_df, x="seniority", y="salary_max", order=existing_order,
                palette="Set2", ax=ax)
    ax.set_title("Phân Phối Lương Theo Cấp Bậc (Seniority)")
    ax.set_xlabel("Cấp bậc")
    ax.set_ylabel("Salary Max (triệu VND)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "03_salary_by_seniority.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: 03_salary_by_seniority.png")

    # --- 2e: Correlation heatmap ---
    numeric_cols = model_df.select_dtypes(include=[np.number]).columns
    corr_cols = [c for c in numeric_cols if model_df[c].nunique() > 1]
    # Select most relevant columns
    key_cols = ["salary_max", "salary_min", "salary_mid", "exp_min", "exp_max",
                "jd_length", "exp_missing"]
    key_cols = [c for c in key_cols if c in corr_cols]
    corr_matrix = model_df[key_cols].corr()

    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(corr_matrix, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, ax=ax, square=True, linewidths=0.5)
    ax.set_title("Ma Trận Tương Quan (Correlation Matrix)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "04_correlation_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: 04_correlation_heatmap.png")

    # --- 2f: Top companies ---
    fig, ax = plt.subplots(figsize=(12, 6))
    top_comp = df["company_name"].value_counts().head(15)
    ax.barh(top_comp.index[::-1], top_comp.values[::-1], color="#9b59b6", alpha=0.8)
    ax.set_title("Top 15 Công Ty Tuyển Dụng Nhiều Nhất")
    ax.set_xlabel("Số tin tuyển dụng")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "05_top_companies.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: 05_top_companies.png")

    # --- 2g: Statistical tests ---
    print("\n" + "=" * 60)
    print("STATISTICAL TESTS")
    print("=" * 60)

    # Normality test on salary
    stat, p = stats.shapiro(valid_sal.sample(min(50, len(valid_sal)), random_state=42))
    print(f"  Shapiro-Wilk test (salary_max): stat={stat:.4f}, p={p:.4f}")
    print(f"    → {'Normal' if p > 0.05 else 'NOT Normal'} distribution (α=0.05)")

    # ANOVA: salary across seniority levels
    groups = [g["salary_max"].dropna().values for _, g in model_df.groupby("seniority") if len(g) >= 5]
    if len(groups) >= 2:
        f_stat, p_val = stats.f_oneway(*groups)
        print(f"  ANOVA (salary ~ seniority): F={f_stat:.2f}, p={p_val:.6f}")
        print(f"    → {'Significant' if p_val < 0.05 else 'Not significant'} difference (α=0.05)")

    # Correlation: exp_min vs salary_max
    valid_both = model_df[["exp_min", "salary_max"]].dropna()
    corr, p_corr = stats.pearsonr(valid_both["exp_min"], valid_both["salary_max"])
    print(f"  Pearson correlation (exp_min vs salary_max): r={corr:.4f}, p={p_corr:.6f}")

    # Salary by experience scatter
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(model_df["exp_min"], model_df["salary_max"], alpha=0.5, c="#3498db", edgecolors="white", s=60)
    z = np.polyfit(model_df["exp_min"].fillna(0), model_df["salary_max"].fillna(0), 1)
    p_line = np.poly1d(z)
    x_range = np.linspace(0, model_df["exp_min"].max(), 100)
    ax.plot(x_range, p_line(x_range), "r--", linewidth=2, label=f"Trend: y={z[0]:.1f}x+{z[1]:.1f}")
    ax.set_title(f"Kinh Nghiệm vs Mức Lương (r={corr:.3f})")
    ax.set_xlabel("Kinh nghiệm tối thiểu (năm)")
    ax.set_ylabel("Salary Max (triệu VND)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "06_exp_vs_salary.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: 06_exp_vs_salary.png")

    # --- 2h: Technology demand ---
    fig, ax = plt.subplots(figsize=(12, 6))
    tech_cols = [c for c in df.columns if c.startswith("tech_")]
    tech_counts = df[tech_cols].sum().sort_values(ascending=True)
    tech_counts.index = [c.replace("tech_", "").title() for c in tech_counts.index]
    tech_counts = tech_counts[tech_counts > 0]
    ax.barh(tech_counts.index, tech_counts.values, color="#e67e22", alpha=0.8)
    ax.set_title("Nhu Cầu Công Nghệ (Technology Demand)")
    ax.set_xlabel("Số lượng tin tuyển dụng")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "07_tech_demand.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: 07_tech_demand.png")


# ===================================================================
# STEP 3: MODEL TRAINING & COMPARISON
# ===================================================================
def train_models(model_df: pd.DataFrame) -> dict:
    """Train and compare multiple ML models for salary prediction."""

    print("\n" + "=" * 60)
    print("MODEL TRAINING & COMPARISON")
    print("=" * 60)

    # Feature selection
    feature_cols = [c for c in model_df.columns if c.startswith(("city_", "seniority_", "tech_"))]
    feature_cols += ["exp_min", "exp_max", "jd_length", "exp_missing"]
    feature_cols = [c for c in feature_cols if c in model_df.columns]

    X = model_df[feature_cols].fillna(0)
    y = model_df["salary_max"]

    print(f"  Features: {len(feature_cols)}")
    print(f"  Samples: {len(X)}")

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Models to compare
    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Lasso Regression": Lasso(alpha=1.0),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, random_state=42, max_depth=5),
    }

    # Try XGBoost if available
    try:
        from xgboost import XGBRegressor
        models["XGBoost"] = XGBRegressor(n_estimators=100, random_state=42, max_depth=5, verbosity=0)
    except (ImportError, OSError, Exception):
        print("  [INFO] XGBoost not available, skipping.")

    results = {}
    print(f"\n  {'Model':<25} {'MAE':>8} {'RMSE':>8} {'R²':>8} {'CV-R²':>8}")
    print("  " + "-" * 60)

    for name, model in models.items():
        # Use scaled data for linear models, raw for tree-based
        if "Forest" in name or "Boosting" in name or "XGB" in name:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            cv = cross_val_score(model, X, y, cv=5, scoring="r2")
        else:
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
            cv = cross_val_score(model, scaler.fit_transform(X), y, cv=5, scoring="r2")

        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        cv_mean = cv.mean()

        results[name] = {"MAE": mae, "RMSE": rmse, "R2": r2, "CV_R2": cv_mean}
        print(f"  {name:<25} {mae:>8.2f} {rmse:>8.2f} {r2:>8.3f} {cv_mean:>8.3f}")

    # Best model
    best = max(results, key=lambda k: results[k]["R2"])
    print(f"\n  ★ Best model: {best} (R²={results[best]['R2']:.3f})")

    # Baseline: predict mean
    baseline_pred = np.full_like(y_test, y_train.mean())
    baseline_mae = mean_absolute_error(y_test, baseline_pred)
    baseline_rmse = np.sqrt(mean_squared_error(y_test, baseline_pred))
    print(f"  ★ Baseline (mean): MAE={baseline_mae:.2f}, RMSE={baseline_rmse:.2f}")
    improvement = (1 - results[best]["MAE"] / baseline_mae) * 100
    print(f"  ★ Improvement over baseline: {improvement:.1f}% reduction in MAE")

    # --- Plot: Model comparison ---
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    model_names = list(results.keys())
    maes = [results[m]["MAE"] for m in model_names]
    r2s = [results[m]["R2"] for m in model_names]

    colors = plt.cm.Set2(np.linspace(0, 1, len(model_names)))
    axes[0].barh(model_names, maes, color=colors, edgecolor="white")
    axes[0].set_title("So Sánh MAE Giữa Các Model")
    axes[0].set_xlabel("Mean Absolute Error (triệu VND)")
    axes[0].axvline(baseline_mae, color="red", linestyle="--", label=f"Baseline MAE={baseline_mae:.1f}")
    axes[0].legend()

    axes[1].barh(model_names, r2s, color=colors, edgecolor="white")
    axes[1].set_title("So Sánh R² Score Giữa Các Model")
    axes[1].set_xlabel("R² Score")
    axes[1].axvline(0, color="gray", linestyle="-", alpha=0.3)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "08_model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: 08_model_comparison.png")

    # --- Plot: Feature importance (from best tree-based model) ---
    tree_models = {k: v for k, v in models.items() if hasattr(v, "feature_importances_")}
    if tree_models:
        best_tree_name = max(tree_models, key=lambda k: results[k]["R2"])
        best_tree = tree_models[best_tree_name]
        importances = pd.Series(best_tree.feature_importances_, index=feature_cols)
        top_features = importances.nlargest(15)

        fig, ax = plt.subplots(figsize=(10, 8))
        top_features.sort_values().plot(kind="barh", ax=ax, color="#3498db", alpha=0.8)
        ax.set_title(f"Top 15 Feature Importance ({best_tree_name})")
        ax.set_xlabel("Importance")
        plt.tight_layout()
        plt.savefig(FIG_DIR / "09_feature_importance.png", dpi=150, bbox_inches="tight")
        plt.close()
        print("  Saved: 09_feature_importance.png")

    # --- Plot: Actual vs Predicted ---
    # Re-predict with best tree model
    if best in tree_models:
        best_model = tree_models[best]
        y_pred_best = best_model.predict(X_test)
    else:
        best_model = models[best]
        y_pred_best = best_model.predict(X_test_scaled)

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(y_test, y_pred_best, alpha=0.5, c="#2ecc71", edgecolors="white", s=60)
    lims = [min(y_test.min(), y_pred_best.min()) - 5, max(y_test.max(), y_pred_best.max()) + 5]
    ax.plot(lims, lims, "r--", alpha=0.8, label="Perfect prediction")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_title(f"Actual vs Predicted — {best}")
    ax.set_xlabel("Actual Salary Max (triệu VND)")
    ax.set_ylabel("Predicted Salary Max (triệu VND)")
    ax.legend()
    ax.set_aspect("equal")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "10_actual_vs_predicted.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved: 10_actual_vs_predicted.png")

    return results


# ===================================================================
# STEP 4: SAVE TO SQLite
# ===================================================================
def save_to_sqlite(cleaned_df: pd.DataFrame, model_df: pd.DataFrame):
    """Persist cleaned and model-ready data back to SQLite."""
    conn = sqlite3.connect(DB_PATH)

    # Drop old tables and recreate
    conn.execute("DROP TABLE IF EXISTS cleaned_jobs")
    conn.execute("DROP TABLE IF EXISTS model_jobs")

    cleaned_df.to_sql("cleaned_jobs", conn, if_exists="replace", index=False)
    model_df.to_sql("model_jobs", conn, if_exists="replace", index=False)

    print(f"\n  Saved cleaned_jobs ({len(cleaned_df)} rows) to SQLite.")
    print(f"  Saved model_jobs ({len(model_df)} rows) to SQLite.")
    conn.close()


# ===================================================================
# MAIN
# ===================================================================
def main():
    print("=" * 60)
    print("TopCV Job Market Analysis Pipeline")
    print("ADY201m — FPT University")
    print("=" * 60)

    # Step 1
    df = load_raw_data()
    cleaned = clean_data(df)
    model_data = create_model_data(cleaned)

    # Step 2
    run_eda(cleaned, model_data)

    # Step 3
    results = train_models(model_data)

    # Step 4
    save_to_sqlite(cleaned, model_data)

    print("\n" + "=" * 60)
    print("Pipeline complete! Check notebooks/figures/ for plots.")
    print("=" * 60)

    return results


if __name__ == "__main__":
    main()

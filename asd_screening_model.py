"""ASD screening prediction using AQ-10 questionnaire data."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    RocCurveDisplay,
)
from sklearn.model_selection import ParameterGrid, StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils import resample

warnings.filterwarnings("ignore")

RANDOM_STATE = 42


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = (
        df.columns.str.strip()
        .str.lower()
        .str.replace(" ", "_")
        .str.replace(r"[^\w]", "", regex=True)
    )
    return df


def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"Original shape: {df.shape}")

    df = standardize_columns(df.replace("?", np.nan))
    df["age"] = pd.to_numeric(df["age"], errors="coerce")

    for col in df.columns:
        if col != "age":
            df[col] = df[col].astype("category")

    df = df.drop_duplicates()
    df = df.loc[:, ~df.T.duplicated()]

    if "classasd" not in df.columns:
        raise ValueError("Expected target column 'classasd' after column standardization.")

    df["classasd"] = df["classasd"].map({"YES": 1, "NO": 0}).astype(int)
    df = df.drop(columns=["result"], errors="ignore")

    print(f"After cleaning and leakage removal: {df.shape}")
    return df


def data_quality_report(df: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    rows = []

    for col in df.columns:
        col_data = df[col]
        missing = col_data.isna().sum()
        row = {
            "column": col,
            "dtype": str(col_data.dtype),
            "missing": int(missing),
            "missing_pct": round(missing / len(df) * 100, 2),
            "unique": int(col_data.nunique(dropna=True)),
        }

        if pd.api.types.is_numeric_dtype(col_data):
            row.update(
                {
                    "mean": col_data.mean(),
                    "median": col_data.median(),
                    "std": col_data.std(),
                    "min": col_data.min(),
                    "max": col_data.max(),
                }
            )
        else:
            mode = col_data.mode(dropna=True)
            row.update(
                {
                    "top_value": mode.iloc[0] if not mode.empty else np.nan,
                    "top_frequency": col_data.value_counts(dropna=True).iloc[0]
                    if col_data.nunique(dropna=True)
                    else 0,
                }
            )

        rows.append(row)

    report = pd.DataFrame(rows)
    report.to_csv(output_dir / "data_quality_report.csv", index=False)
    return report


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["age"] = df["age"].fillna(df["age"].median())
    for col in df.select_dtypes(include=["category", "object"]).columns:
        mode = df[col].mode(dropna=True)
        if not mode.empty:
            df[col] = df[col].fillna(mode.iloc[0])

    q1 = df["age"].quantile(0.25)
    q3 = df["age"].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    df["age"] = np.clip(df["age"], lower, upper)

    scaler = StandardScaler()
    df["age_log_scaled"] = scaler.fit_transform(np.log1p(df[["age"]]))
    df = df.drop(columns=["age"], errors="ignore")

    for col in df.columns:
        if col != "classasd" and df[col].nunique(dropna=True) == 2:
            if not pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].astype("category").cat.codes

    return pd.get_dummies(df, drop_first=True)


def split_data(df_encoded: pd.DataFrame):
    X = df_encoded.drop(columns=["classasd"])
    y = df_encoded["classasd"]

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=0.25,
        stratify=y_train_full,
        random_state=RANDOM_STATE,
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


def oversample_training_data(X_train, y_train):
    train_df = X_train.copy().assign(classasd=y_train)
    majority = train_df[train_df["classasd"] == 0]
    minority = train_df[train_df["classasd"] == 1]

    minority_upsampled = resample(
        minority,
        replace=True,
        n_samples=len(majority),
        random_state=RANDOM_STATE,
    )

    balanced = pd.concat([majority, minority_upsampled]).sample(
        frac=1, random_state=RANDOM_STATE
    )

    return balanced.drop(columns="classasd"), balanced["classasd"]


def evaluate(model, X, y) -> dict[str, float]:
    y_pred = model.predict(X)
    y_prob = model.predict_proba(X)[:, 1]

    return {
        "accuracy": accuracy_score(y, y_pred),
        "precision": precision_score(y, y_pred, zero_division=0),
        "recall": recall_score(y, y_pred, zero_division=0),
        "f1": f1_score(y, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y, y_prob),
    }


def tune_logistic_regression(X_train, y_train, X_val, y_val) -> tuple[LogisticRegression, pd.DataFrame]:
    param_grid = {
        "C": [0.01, 0.1, 1, 10],
        "penalty": ["l1", "l2"],
        "solver": ["liblinear", "saga"],
    }

    rows = []
    best_model = None
    best_score = -np.inf

    for params in ParameterGrid(param_grid):
        if params["penalty"] == "l1" and params["solver"] not in {"liblinear", "saga"}:
            continue

        model = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE, **params)
        model.fit(X_train, y_train)

        train_metrics = evaluate(model, X_train, y_train)
        val_metrics = evaluate(model, X_val, y_val)

        row = {
            **params,
            **{f"train_{k}": v for k, v in train_metrics.items()},
            **{f"val_{k}": v for k, v in val_metrics.items()},
        }
        rows.append(row)

        if val_metrics["f1"] > best_score:
            best_score = val_metrics["f1"]
            best_model = model

    return best_model, pd.DataFrame(rows).sort_values("val_f1", ascending=False)


def cross_validate_model(model, X_train, y_train) -> pd.DataFrame:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows = []

    for fold, (train_idx, val_idx) in enumerate(cv.split(X_train, y_train), start=1):
        fold_model = LogisticRegression(
            C=model.C,
            penalty=model.penalty,
            solver=model.solver,
            max_iter=1000,
            random_state=RANDOM_STATE,
        )
        fold_model.fit(X_train.iloc[train_idx], y_train.iloc[train_idx])
        metrics = evaluate(fold_model, X_train.iloc[val_idx], y_train.iloc[val_idx])
        rows.append({"fold": fold, **metrics})

    return pd.DataFrame(rows)


def assign_feature_group(feature: str) -> str:
    feature = feature.lower()

    if re.match(r"^a\d+_score$", feature) or re.match(r"^a\d+$", feature):
        return "AQ-10 behavioral items"
    if "age" in feature:
        return "Age"
    if feature.startswith("contry_of_res") or feature.startswith("country"):
        return "Country of residence"
    if feature.startswith("ethnicity"):
        return "Ethnicity"
    if feature.startswith("gender"):
        return "Gender"
    return "Other features"


def save_interpretability_outputs(model, X_train, output_dir: Path) -> pd.DataFrame:
    coef_df = pd.DataFrame(
        {
            "feature": X_train.columns,
            "coefficient": model.coef_[0],
        }
    )
    coef_df["abs_coefficient"] = coef_df["coefficient"].abs()
    coef_df["feature_group"] = coef_df["feature"].apply(assign_feature_group)
    coef_df = coef_df.sort_values("abs_coefficient", ascending=False)
    coef_df.to_csv(output_dir / "logistic_feature_importance.csv", index=False)

    top = coef_df.head(20).iloc[::-1]
    plt.figure(figsize=(9, 7))
    plt.barh(top["feature"], top["abs_coefficient"])
    plt.title("Top Logistic Regression Predictors")
    plt.xlabel("Absolute coefficient")
    plt.tight_layout()
    plt.savefig(output_dir / "top_logistic_coefficients.png", dpi=300)
    plt.close()

    grouped = (
        coef_df.groupby("feature_group")["abs_coefficient"]
        .mean()
        .sort_values(ascending=True)
    )
    plt.figure(figsize=(8, 5))
    grouped.plot(kind="barh")
    plt.title("Mean Coefficient Magnitude by Feature Group")
    plt.xlabel("Mean absolute coefficient")
    plt.tight_layout()
    plt.savefig(output_dir / "coefficient_importance_by_group.png", dpi=300)
    plt.close()

    return coef_df


def save_plots(model, X_test, y_test, metrics_df, cv_df, output_dir: Path) -> None:
    metrics_plot = metrics_df.set_index("split")
    metrics_plot.plot(kind="bar", figsize=(10, 6))
    plt.title("Train, Validation, and Test Performance")
    plt.ylabel("Score")
    plt.xticks(rotation=0)
    plt.ylim(0, 1.05)
    plt.tight_layout()
    plt.savefig(output_dir / "model_metrics_comparison.png", dpi=300)
    plt.close()

    RocCurveDisplay.from_estimator(model, X_test, y_test)
    plt.title("ROC Curve - Logistic Regression")
    plt.tight_layout()
    plt.savefig(output_dir / "roc_curve_test.png", dpi=300)
    plt.close()

    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Confusion Matrix - Test Set")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(output_dir / "confusion_matrix_test.png", dpi=300)
    plt.close()

    cv_plot = cv_df.melt(id_vars="fold", var_name="metric", value_name="score")
    cv_plot = cv_plot[cv_plot["metric"].isin(["accuracy", "f1", "roc_auc"])]
    plt.figure(figsize=(8, 5))
    sns.lineplot(data=cv_plot, x="fold", y="score", hue="metric", marker="o")
    plt.title("Fold-wise Cross-Validation Performance")
    plt.ylim(0.8, 1.02)
    plt.tight_layout()
    plt.savefig(output_dir / "cross_validation_performance.png", dpi=300)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ASD AQ-10 screening model.")
    parser.add_argument("--data-path", default="data/Autism.csv")
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()

    data_path = Path(args.data_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)

    df = load_data(data_path)
    data_quality_report(df, output_dir)

    df_encoded = preprocess(df)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df_encoded)
    X_train_bal, y_train_bal = oversample_training_data(X_train, y_train)

    best_model, tuning_df = tune_logistic_regression(X_train_bal, y_train_bal, X_val, y_val)
    tuning_df.to_csv(output_dir / "logistic_tuning_results.csv", index=False)

    cv_df = cross_validate_model(best_model, X_train_bal, y_train_bal)
    cv_df.to_csv(output_dir / "cross_validation_results.csv", index=False)

    best_model.fit(X_train_bal, y_train_bal)
    metrics_df = pd.DataFrame(
        [
            {"split": "train", **evaluate(best_model, X_train_bal, y_train_bal)},
            {"split": "validation", **evaluate(best_model, X_val, y_val)},
            {"split": "test", **evaluate(best_model, X_test, y_test)},
        ]
    )
    metrics_df.to_csv(output_dir / "model_metrics_comparison.csv", index=False)

    coef_df = save_interpretability_outputs(best_model, X_train_bal, output_dir)
    save_plots(best_model, X_test, y_test, metrics_df, cv_df, output_dir)

    print("\nBest logistic regression model:")
    print({"C": best_model.C, "penalty": best_model.penalty, "solver": best_model.solver})

    print("\nFinal metrics:")
    print(metrics_df.to_string(index=False))

    print("\nCross-validation summary:")
    print(cv_df[["accuracy", "f1", "roc_auc"]].agg(["mean", "std"]).to_string())

    print("\nTop predictors:")
    print(coef_df[["feature", "coefficient", "abs_coefficient"]].head(10).to_string(index=False))


if __name__ == "__main__":
    main()

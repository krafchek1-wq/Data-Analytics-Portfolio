# ASD Screening Prediction with AQ-10 Responses

## Problem

This project predicts adult ASD screening outcomes from AQ-10 questionnaire responses and demographic/contextual information. The goal is to evaluate whether a transparent machine learning model can support early-stage screening workflows by estimating ASD-positive screening risk.

The model is not a diagnostic system. It is a decision-support analysis that emphasizes interpretability, recall, and ethical caution.

## Data

```python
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
DATA_PATH = Path("data/Autism.csv")
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)
```

```python
df = pd.read_csv(DATA_PATH)
print(df.shape)
df.head()
```

The dataset contains 704 rows and 21 columns. After duplicate removal and leakage-column removal, the modeling dataset contains 699 rows and 20 columns. The target is `classasd`, a binary ASD screening outcome. The original `result` field is removed before modeling because it is a direct score derived from AQ-10 responses and would create target leakage.

## Methodology

### Data Cleaning

```python
def standardize_columns(frame):
    frame = frame.copy()
    frame.columns = (
        frame.columns.str.strip()
        .str.lower()
        .str.replace(" ", "_")
        .str.replace(r"[^\w]", "", regex=True)
    )
    return frame


df = standardize_columns(df.replace("?", np.nan))
df["age"] = pd.to_numeric(df["age"], errors="coerce")

for col in df.columns:
    if col != "age":
        df[col] = df[col].astype("category")

df = df.drop_duplicates()
df = df.loc[:, ~df.T.duplicated()]
df["classasd"] = df["classasd"].map({"YES": 1, "NO": 0}).astype(int)
df = df.drop(columns=["result"], errors="ignore")
```

### Missing Values and Age Processing

```python
df["age"] = df["age"].fillna(df["age"].median())

for col in df.select_dtypes(include=["category", "object"]).columns:
    mode = df[col].mode(dropna=True)
    if not mode.empty:
        df[col] = df[col].fillna(mode.iloc[0])

q1 = df["age"].quantile(0.25)
q3 = df["age"].quantile(0.75)
iqr = q3 - q1
df["age"] = np.clip(df["age"], q1 - 1.5 * iqr, q3 + 1.5 * iqr)

scaler = StandardScaler()
df["age_log_scaled"] = scaler.fit_transform(np.log1p(df[["age"]]))
df = df.drop(columns=["age"], errors="ignore")
```

Age is the only continuous variable. It is median-imputed, capped using the IQR rule, log-transformed, and standardized.

### Encoding

```python
for col in df.columns:
    if col != "classasd" and df[col].nunique(dropna=True) == 2:
        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].astype("category").cat.codes

df_encoded = pd.get_dummies(df, drop_first=True)
```

Binary variables are represented as 0/1 values, while nominal categorical features are one-hot encoded.

### Train, Validation, and Test Split

```python
X = df_encoded.drop(columns=["classasd"])
y = df_encoded["classasd"]

X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_full,
    y_train_full,
    test_size=0.25,
    stratify=y_train_full,
    random_state=RANDOM_STATE,
)
```

The split produces 60% training, 20% validation, and 20% test data. Stratification preserves the ASD/non-ASD class ratio.

### Training-Only Oversampling

```python
train_df = X_train.copy().assign(classasd=y_train)
majority = train_df[train_df["classasd"] == 0]
minority = train_df[train_df["classasd"] == 1]

minority_upsampled = resample(
    minority,
    replace=True,
    n_samples=len(majority),
    random_state=RANDOM_STATE,
)

train_balanced = pd.concat([majority, minority_upsampled]).sample(
    frac=1, random_state=RANDOM_STATE
)

X_train_bal = train_balanced.drop(columns="classasd")
y_train_bal = train_balanced["classasd"]
```

Oversampling is applied only to the training set. Validation and test sets remain unchanged to preserve realistic performance estimates.

## Analysis

### Model Selection

Logistic Regression was selected because this is a healthcare-adjacent screening problem where interpretability is important. Coefficients can be inspected directly, and the model remains easy to explain to non-technical stakeholders.

```python
def evaluate(model, X, y):
    pred = model.predict(X)
    proba = model.predict_proba(X)[:, 1]

    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, proba),
    }
```

### Hyperparameter Tuning

```python
param_grid = {
    "C": [0.01, 0.1, 1, 10],
    "penalty": ["l1", "l2"],
    "solver": ["liblinear", "saga"],
}

results = []
best_model = None
best_f1 = -np.inf

for params in ParameterGrid(param_grid):
    model = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE, **params)
    model.fit(X_train_bal, y_train_bal)

    val_metrics = evaluate(model, X_val, y_val)
    results.append({**params, **val_metrics})

    if val_metrics["f1"] > best_f1:
        best_f1 = val_metrics["f1"]
        best_model = model

tuning_results = pd.DataFrame(results).sort_values("f1", ascending=False)
tuning_results.head()
```

## Results

```python
best_model.fit(X_train_bal, y_train_bal)

metrics_df = pd.DataFrame(
    [
        {"split": "train", **evaluate(best_model, X_train_bal, y_train_bal)},
        {"split": "validation", **evaluate(best_model, X_val, y_val)},
        {"split": "test", **evaluate(best_model, X_test, y_test)},
    ]
)

metrics_df
```

Final test performance:

- Accuracy: 0.9929
- Precision: 1.0000
- Recall: 0.9730
- F1: 0.9863
- ROC-AUC: 0.9995

### Cross-Validation

```python
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_rows = []

for fold, (train_idx, val_idx) in enumerate(cv.split(X_train_bal, y_train_bal), start=1):
    fold_model = LogisticRegression(
        C=best_model.C,
        penalty=best_model.penalty,
        solver=best_model.solver,
        max_iter=1000,
        random_state=RANDOM_STATE,
    )
    fold_model.fit(X_train_bal.iloc[train_idx], y_train_bal.iloc[train_idx])
    cv_rows.append({"fold": fold, **evaluate(fold_model, X_train_bal.iloc[val_idx], y_train_bal.iloc[val_idx])})

cv_df = pd.DataFrame(cv_rows)
cv_df[["accuracy", "f1", "roc_auc"]].agg(["mean", "std"])
```

Cross-validation performance was stable, with near-perfect ROC-AUC and low fold-to-fold variance.

### Interpretability

```python
coef_df = pd.DataFrame(
    {
        "feature": X_train_bal.columns,
        "coefficient": best_model.coef_[0],
    }
)
coef_df["abs_coefficient"] = coef_df["coefficient"].abs()
coef_df = coef_df.sort_values("abs_coefficient", ascending=False)
coef_df.head(10)
```

The strongest predictors were AQ-10 behavioral items, including `a1_score`, `a5_score`, `a9_score`, `a8_score`, and `a6_score`. This supports the conclusion that the model is primarily learning from clinically relevant screening responses rather than demographic proxies.

## Conclusion

The cleaned project demonstrates that AQ-10 responses can be modeled with high predictive performance using an interpretable Logistic Regression classifier. The model is useful as a portfolio demonstration of healthcare analytics, class imbalance handling, feature preprocessing, and transparent model interpretation.

The model should be framed as screening support only. It should not be interpreted as diagnostic confirmation, and any deployment would require clinical validation, bias review, privacy controls, and human oversight.

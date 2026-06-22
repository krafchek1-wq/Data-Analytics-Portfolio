# ASD Screening Prediction with AQ-10 Responses

## Problem

Autism Spectrum Disorder (ASD) screening is often constrained by time, clinical access, and specialist availability. This project evaluates whether machine learning can support early-stage ASD screening by predicting ASD screening outcomes from AQ-10 behavioral responses and demographic attributes.

The model is intended as a decision-support tool, not a diagnostic replacement. In a healthcare-adjacent setting, interpretability and false-negative awareness matter as much as raw predictive performance.

## Data

The project uses the AQ-10 adult autism screening dataset:

- Source file: `data/Autism.csv`
- Original shape: 704 rows and 21 columns
- Modeling shape after duplicate removal and leakage-column removal: 699 rows and 20 columns
- Target: `classasd`
  - `YES`: ASD-positive screening outcome
  - `NO`: non-ASD screening outcome
- Class balance: approximately 73% non-ASD and 27% ASD

Key feature groups:

- AQ-10 behavioral screening items: `a1_score` through `a10_score`
- Demographics: age, gender, ethnicity, country of residence
- Clinical/context indicators: jaundice history, family ASD history, prior app use, relation

The original `result` score was removed before modeling because it directly summarizes the AQ-10 responses and would create target leakage.

## Methodology

1. **Data cleaning**
   - Standardized column names.
   - Converted `?` values to missing values.
   - Converted age to numeric.
   - Removed duplicate rows and duplicate columns.
   - Mapped `classasd` to a binary target.

2. **Preprocessing**
   - Imputed missing age values with the median.
   - Imputed categorical missing values with the mode.
   - Capped age outliers with the IQR rule.
   - Log-transformed and standardized age.
   - One-hot encoded nominal categorical features.

3. **Data splitting**
   - 60% train
   - 20% validation
   - 20% test
   - Stratified by ASD outcome

4. **Class imbalance handling**
   - Random oversampling was applied only to the training set.
   - Validation and test sets were left in their natural class distribution.

5. **Modeling**
   - Logistic Regression was selected for interpretability.
   - Hyperparameters were tuned across regularization strength, penalty type, and solver.
   - The final model was evaluated with accuracy, precision, recall, F1, and ROC-AUC.

6. **Interpretability**
   - Logistic coefficients were used to identify the strongest directional predictors.
   - Optional SHAP analysis groups features into behavioral, demographic, age, and other categories.

## Analysis

The dataset is highly learnable after removing the leakage-prone `result` column. The AQ-10 behavioral items dominate the model signal, while demographic features generally contribute less and should be interpreted cautiously.

The project intentionally keeps Logistic Regression as the primary model. This is appropriate for a screening context because the model is transparent, coefficient-driven, easy to audit, and still performs strongly.

## Results

The final Logistic Regression model achieved:

| Split | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Train | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Test | 0.9929 | 1.0000 | 0.9730 | 0.9863 | 0.9995 |

Five-fold cross-validation on the balanced training set showed stable performance:

- Mean accuracy: 0.9934
- Mean F1: 0.9935
- Mean ROC-AUC: 0.9998

Top coefficient-driven predictors were primarily AQ-10 items, especially:

- `a1_score`
- `a5_score`
- `a9_score`
- `a8_score`
- `a6_score`

## Conclusion

The final model demonstrates that AQ-10 behavioral responses contain strong predictive signal for ASD screening outcomes. Logistic Regression provides a strong balance of performance and interpretability, making it suitable for a portfolio project focused on transparent healthcare analytics.

The main caution is that this model should support screening workflows only. It should not be used as a clinical diagnosis tool, and demographic effects should not be over-interpreted as causal.

## Repository Structure

- `README.md`: Portfolio-ready project summary
- `asd_aq10_screening_cleaned.md`: Cleaned notebook-style workflow
- `asd_screening_model.py`: Reproducible Python pipeline
- `data/Autism.csv`: Project dataset
- `requirements.txt`: Python dependencies

## How to Run

```bash
pip install -r requirements.txt
python asd_screening_model.py
```

Outputs are written to `outputs/`.

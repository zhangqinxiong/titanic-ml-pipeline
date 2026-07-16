# Titanic - Machine Learning from Disaster

## Goal

Build a binary classifier predicting passenger survival (0/1) on the Titanic dataset, using CatBoost with 5-fold cross-validation.

## Data

- `train.csv`: 891 rows, 12 columns (incl. `Survived` target)
- `test.csv`: 418 rows, 11 columns (no target)

## Feature Processing

### Drop columns
- `PassengerId` — ID, not a feature
- `Name` — high-cardinality text
- `Ticket` — high-cardinality text
- `Cabin` — 77%+ missing (ratio >= 50%), drop column

### Ordinal Encoding
- `Pclass` — 1/2/3, preserve order as-is

### One-Hot Encoding
- `Sex` — male/female
- `Embarked` — C/Q/S

### Numeric (keep as-is)
- `Age` — impute missing with median (train: 19.9% missing, test: 20.6%)
- `SibSp` — no missing
- `Parch` — no missing
- `Fare` — impute missing with median (test: 1 missing)

### Missing value imputation logic
For each feature:
- If missing ratio >= 50% → drop the column
- If missing ratio < 50% → impute with median (numeric) / mode (categorical)

## Model

- **Algorithm**: CatBoostClassifier
- **Parameters**: defaults
  - `iterations` (default: 1000, but early stopping will cut short)
  - `early_stopping_rounds=50`
  - `eval_metric='Accuracy'`
  - `auto_class_weights='Balanced'`
  - `task_type='CPU'`
- **Validation**: 5-fold stratified cross-validation
- **Prediction**: average predictions from 5 folds → final submission

## Output

- File: `submission.csv`
- Columns: `PassengerId`, `Survived`
- Rows: 418 (matching test.csv order)

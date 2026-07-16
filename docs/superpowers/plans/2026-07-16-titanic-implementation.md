# Titanic Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train a CatBoost model with 5-fold CV on the Titanic dataset and produce `submission.csv`.

**Architecture:** Single Python script that loads CSV, processes features (ordinal/one-hot encoding, median imputation), trains CatBoost with stratified 5-fold CV, averages predictions, and writes submission.

**Tech Stack:** Python 3, pandas, numpy, scikit-learn, catboost

**Spec:** `docs/superpowers/specs/2026-07-16-titanic-design.md`

## Global Constraints

- Use CatBoost default parameters, CPU, early_stopping_rounds=50, eval_metric='Accuracy', auto_class_weights='Balanced'
- Ordinal encoding for Pclass (keep as int 1/2/3)
- One-hot encoding for Sex, Embarked
- Drop columns: PassengerId, Name, Ticket, Cabin
- Impute numeric missing with median, categorical missing with mode
- Drop columns with >= 50% missing ratio (Cabin)
- 5-fold stratified CV, average predictions for submission
- Submission: PassengerId, Survived columns, sorted by PassengerId

---

### Task 1: Create the training script

**Files:**
- Create: `train.py`

**Interfaces:**
- Consumes: `train.csv`, `test.csv` in project root
- Produces: `submission.csv` in project root

- [ ] **Step 1: Write the full training script**

```python
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold

SEED = 42
N_FOLDS = 5

train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')

id_col = 'PassengerId'
target_col = 'Survived'
drop_cols = ['PassengerId', 'Name', 'Ticket', 'Cabin']
ordinal_cols = ['Pclass']
onehot_cols = ['Sex', 'Embarked']
numeric_cols = ['Age', 'SibSp', 'Parch', 'Fare']

X = train.drop(columns=[target_col])
y = train[target_col]
X_test = test.copy()

X.drop(columns=drop_cols, inplace=True)
X_test.drop(columns=drop_cols, inplace=True)

for c in onehot_cols:
    joined = pd.concat([X[c], X_test[c]], axis=0)
    dummies = pd.get_dummies(joined, prefix=c)
    X_d = dummies.iloc[:len(X)]
    X_test_d = dummies.iloc[len(X):]
    X = X.join(X_d).drop(columns=[c])
    X_test = X_test.join(X_test_d).drop(columns=[c])

for c in numeric_cols:
    val = X[c].median()
    X[c] = X[c].fillna(val)
    X_test[c] = X_test[c].fillna(val)

for c in onehot_cols:
    mode_val = X[c].mode()[0] if c in X.columns else None
    if mode_val is not None:
        X_test[c] = X_test[c].fillna(mode_val)

feature_cols = [
    c for c in X.columns
    if c not in drop_cols and c != target_col
]

skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
test_preds = np.zeros((len(X_test), N_FOLDS))

for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

    model = CatBoostClassifier(
        random_seed=SEED,
        early_stopping_rounds=50,
        eval_metric='Accuracy',
        auto_class_weights='Balanced',
        task_type='CPU',
        verbose=100,
    )
    model.fit(
        X_train, y_train,
        eval_set=(X_val, y_val),
        use_best_model=True,
    )
    test_preds[:, fold] = model.predict_proba(X_test)[:, 1]

avg_preds = (test_preds.mean(axis=1) >= 0.5).astype(int)

submission = pd.DataFrame({
    id_col: test[id_col],
    target_col: avg_preds,
})
submission.to_csv('submission.csv', index=False)
print(f'Submission saved: {len(submission)} rows')
```

- [ ] **Step 2: Run the script**

Run: `python train.py`

Expected: Script completes without error, outputs `submission.csv` with 418 rows and columns `PassengerId, Survived`.

- [ ] **Step 3: Verify submission format**

Run:
```bash
python3 -c "
import pandas as pd
sub = pd.read_csv('submission.csv')
assert list(sub.columns) == ['PassengerId', 'Survived']
assert len(sub) == 418
assert sub['Survived'].isin([0, 1]).all()
print('Submission valid')
"
```

Expected: Prints "Submission valid"

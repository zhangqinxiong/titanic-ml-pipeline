import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold

SEED = 42
N_FOLDS = 5

train = pd.read_csv('input/train.csv')
test = pd.read_csv('input/test.csv')

id_col = 'PassengerId'
target_col = 'Survived'
drop_cols = ['PassengerId', 'Ticket', 'Cabin', 'Name']
onehot_cols = ['Sex', 'Embarked']
numeric_cols = ['Age', 'SibSp', 'Parch', 'Fare', 'FamilySize']

rare_titles = ['Dr', 'Rev', 'Col', 'Major', 'Capt', 'Sir', 'Lady', 'Countess',
               'Don', 'Jonkheer', 'Mme', 'Mlle', 'Ms']
title_order = {'Mrs': 5, 'Miss': 4, 'Master': 3, 'Rare': 2, 'Mr': 1}

def extract_title(df):
    titles = df['Name'].str.extract(r',\s*([^\.]+)\.', expand=False)
    return titles.map(lambda t: 'Rare' if t in rare_titles else t).map(title_order)

X = train.drop(columns=[target_col])
y = train[target_col]
X_test = test.copy()

X['Title'] = extract_title(X)
X_test['Title'] = extract_title(X_test)

X['FamilySize'] = X['SibSp'] + X['Parch'] + 1
X_test['FamilySize'] = X_test['SibSp'] + X_test['Parch'] + 1

X.drop(columns=drop_cols, inplace=True)
X_test.drop(columns=drop_cols, inplace=True)

for c in numeric_cols:
    val = X[c].median()
    X[c] = X[c].fillna(val)
    X_test[c] = X_test[c].fillna(val)

for c in onehot_cols:
    if c in X.columns:
        mode_val = X[c].mode()[0]
        X[c] = X[c].fillna(mode_val)
        X_test[c] = X_test[c].fillna(mode_val)

for c in onehot_cols:
    combined = pd.concat([X[c], X_test[c]], axis=0)
    dummies = pd.get_dummies(combined, prefix=c)
    X_d = dummies.iloc[:len(X)]
    X_test_d = dummies.iloc[len(X):]
    X = pd.concat([X, X_d.reindex(columns=dummies.columns)], axis=1).drop(columns=[c])
    X_test = pd.concat([X_test, X_test_d.reindex(columns=dummies.columns)], axis=1).drop(columns=[c])

skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
test_preds = np.zeros((len(X_test), N_FOLDS))
val_scores = []

for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

    model = CatBoostClassifier(
        random_seed=SEED,
        early_stopping_rounds=50,
        eval_metric='Accuracy',
        auto_class_weights='Balanced',
        task_type='CPU',
        verbose=False,
    )
    model.fit(
        X_train, y_train,
        eval_set=(X_val, y_val),
        use_best_model=True,
    )
    preds = model.predict(X_val)
    acc = (preds == y_val.values.reshape(-1)).mean()
    val_scores.append(acc)
    print(f'Fold {fold+1}: val_acc = {acc:.4f}')
    test_preds[:, fold] = model.predict_proba(X_test)[:, 1]

print(f'\nCV Accuracy: {np.mean(val_scores):.4f} ± {np.std(val_scores):.4f}')

avg_preds = (test_preds.mean(axis=1) >= 0.5).astype(int)

submission = pd.DataFrame({
    id_col: test[id_col],
    target_col: avg_preds,
})
submission.to_csv('output/submission.csv', index=False)
print(f'Submission saved: {len(submission)} rows')

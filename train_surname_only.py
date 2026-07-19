import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, log_loss

SEED = 42
N_FOLDS = 5

train = pd.read_csv('input/train.csv')
test = pd.read_csv('input/test.csv')

id_col = 'PassengerId'
target_col = 'Survived'

y = train[target_col]
X = train.drop(columns=[target_col])
X_test = test.copy()
n_train = len(X)

combined = pd.concat([X, X_test], ignore_index=True)

# --- Title ---
rare_titles = ['Dr', 'Rev', 'Col', 'Major', 'Capt', 'Sir', 'Lady', 'Countess',
               'Don', 'Jonkheer', 'Mme', 'Mlle', 'Ms']
title_order = {'Mrs': 5, 'Miss': 4, 'Master': 3, 'Rare': 2, 'Mr': 1}

def extract_title(df):
    titles = df['Name'].str.extract(r',\s*([^\.]+)\.', expand=False)
    return titles.map(lambda t: 'Rare' if t in rare_titles else t).map(title_order)

combined['Title'] = extract_title(combined)

# --- FamilySize ---
combined['FamilySize'] = combined['SibSp'] + combined['Parch'] + 1

X = combined.iloc[:n_train].copy()
X_test = combined.iloc[n_train:].copy()

# --- Surname data leak only ---
X['Surname'] = X['Name'].str.split(',').str[0].str.strip()
X_test['Surname'] = X_test['Name'].str.split(',').str[0].str.strip()

all_family = pd.concat([X['Surname'], X_test['Surname']], ignore_index=True)
family_counts = all_family.value_counts()
X['FamilyGroup'] = X['Surname'].map(family_counts)
X_test['FamilyGroup'] = X_test['Surname'].map(family_counts)

X_with_y = X.copy()
X_with_y['Survived'] = y.values

female_child = X_with_y[(X_with_y['FamilyGroup'] >= 2) &
                        ((X_with_y['Age'] <= 16) | (X_with_y['Sex'] == 'female'))]
dead_list = set(
    female_child.groupby('Surname')['Survived'].mean()
    .pipe(lambda s: s[s == 0]).index
)

male_adult = X_with_y[(X_with_y['FamilyGroup'] >= 2) &
                      (X_with_y['Age'] > 16) & (X_with_y['Sex'] == 'male')]
survived_list = set(
    male_adult.groupby('Surname')['Survived'].mean()
    .pipe(lambda s: s[s == 1]).index
)

dead_mask = X_test['Surname'].isin(dead_list)
X_test.loc[dead_mask, ['Sex', 'Age', 'Title']] = ['male', 28.0, title_order['Mr']]

survived_mask = X_test['Surname'].isin(survived_list)
X_test.loc[survived_mask, ['Sex', 'Age', 'Title']] = ['female', 5.0, title_order['Miss']]

# --- Missing values ---
for c in ['Age', 'Fare']:
    val = X[c].median()
    X[c] = X[c].fillna(val)
    X_test[c] = X_test[c].fillna(val)

for c in ['Embarked']:
    val = X[c].mode()[0]
    X[c] = X[c].fillna(val)

# --- Drop unused ---
drop_cols = ['PassengerId', 'Name', 'Ticket', 'Cabin', 'Surname', 'FamilyGroup']
X.drop(columns=drop_cols, inplace=True)
X_test.drop(columns=drop_cols, inplace=True)

# --- One-hot encode ---
for c in ['Sex', 'Embarked', 'Title']:
    combined_cat = pd.concat([X[c], X_test[c]], axis=0)
    dummies = pd.get_dummies(combined_cat, prefix=c)
    X = pd.concat([X, dummies.iloc[:len(X)].reindex(columns=dummies.columns)], axis=1).drop(columns=[c])
    X_test = pd.concat([X_test, dummies.iloc[len(X):].reindex(columns=dummies.columns)], axis=1).drop(columns=[c])

for col in X_test.columns:
    if col not in X.columns:
        X_test.drop(columns=[col], inplace=True)
for col in X.columns:
    if col not in X_test.columns:
        X_test[col] = 0

X = X[X.columns.sort_values()]
X_test = X_test[X.columns.sort_values()]

# --- CV ---
skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
val_losses, val_accs, val_f1s = [], [], []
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
        verbose=False,
    )
    model.fit(X_train, y_train, eval_set=(X_val, y_val), use_best_model=True)

    preds = model.predict(X_val)
    proba = model.predict_proba(X_val)

    val_losses.append(log_loss(y_val, proba))
    val_accs.append(accuracy_score(y_val, preds))
    val_f1s.append(f1_score(y_val, preds))

    print(f'Fold {fold+1}: loss={val_losses[-1]:.4f}  acc={val_accs[-1]:.4f}  f1={val_f1s[-1]:.4f}')

    test_preds[:, fold] = model.predict_proba(X_test)[:, 1]

print(f'\nCV LogLoss: {np.mean(val_losses):.4f} ± {np.std(val_losses):.4f}')
print(f'CV Accuracy: {np.mean(val_accs):.4f} ± {np.std(val_accs):.4f}')
print(f'CV F1: {np.mean(val_f1s):.4f} ± {np.std(val_f1s):.4f}')

avg_preds = (test_preds.mean(axis=1) >= 0.5).astype(int)

submission = pd.DataFrame({id_col: test[id_col], target_col: avg_preds})
submission.to_csv('output/submission_surname_only.csv', index=False)
print(f'\nSubmission saved: {len(submission)} rows')

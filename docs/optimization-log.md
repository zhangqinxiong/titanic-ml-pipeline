# Titanic Optimization Log

## Environment

- Python 3.11 + scikit-learn 1.7.2 + catboost 1.2.10 + xgboost 3.2.0 + lightgbm 4.6.0
- Data: `input/train.csv` (891 rows), `input/test.csv` (418 rows)
- CV: Stratified 5-fold, random_state=42

## Base Preprocessing (V0)

### Columns
- **Ordinal**: Pclass (1/2/3)
- **One-Hot**: Sex (male/female), Embarked (C/Q/S)
- **Numeric**: Age, SibSp, Parch, Fare
- **Dropped**: PassengerId, Ticket, Cabin, Name

### Missing Value Rules
- Ratio >= 50% → drop column (Cabin: 77%)
- Ratio < 50% → impute (Age: median, Embarked: mode, Fare: median)

### Model
- CatBoostClassifier (defaults, CPU)
- `early_stopping_rounds=50`, `eval_metric='Accuracy'`, `auto_class_weights='Balanced'`
- 5-fold CV, average test probabilities → threshold 0.5

## Feature Experiments

### V1: +Title (ordinal)

Extract title from Name via regex `r',\s*([^\.]+)\.'`.

| Title → Encoding | Survival Rate |
|---|---|
| Mrs → 5 | 79% |
| Miss → 4 | 70% |
| Master → 3 | 58% |
| Rare → 2 | ~50% |
| Mr → 1 | 16% |

Rare titles (grouped): Dr, Rev, Col, Major, Capt, Sir, Lady, Countess, Don, Jonkheer, Mme, Mlle, Ms

**Public: 0.77511**

### V2: +Title +FamilySize

`FamilySize = SibSp + Parch + 1`

| Size | Survival |
|---|---|
| 1 | 30% |
| 2 | 55% |
| 3 | 58% |
| 4 | 72% |
| 5+ | 0-33% |

**Public: 0.77751** ✅ (best so far)

### V3: +Title +FamilySize +IsAlone

`IsAlone = (FamilySize == 1)`

- Alone: 30%, Not alone: 51%
- Redundant with FamilySize

**Public: 0.77751** (= V2)

### V4: +Title +FamilySize +Deck

Extract deck letter from Cabin (`r'^([A-Z])'`), NaN → 'U'. One-hot encoded.

| Deck | Survival | Count |
|---|---|---|
| D | 76% | 33 |
| E | 75% | 32 |
| B | 74% | 47 |
| U | 30% | 687 |

CV highest (0.8406) but public LB lower.

**Public: 0.77511** (= V1)

### V5: +Title +FamilySize +TicketType +TicketGroupSize

- `TicketType`: first letter of non-numeric prefix (e.g., PC 17599 → P), pure numeric → Z
- `TicketGroupSize`: count of shared ticket number, capped at 6

CV improved but public LB dropped further — overfit.

**Public: 0.75598** ❌

### V6: +Title +FamilySize +FarePerPerson

`FarePerPerson = Fare / FamilySize`

| Group | Survival |
|---|---|
| High (above median) | 51% |
| Low (below median) | 26% |

CatBoost trees can't learn the division interaction, so this is genuine new signal. But public LB didn't reflect it.

**Public: 0.77511** (= V1)

### V7: -Title +FamilySize +FarePerPerson +HasCabin

Removed Title (thought it wasn't helping) + added HasCabin (Cabin.notna() as binary).

- HasCabin: 67%, No: 30%
- But highly correlated with Pclass

**Public: 0.76794** ❌ — Title removal hurt

### V8: -Title -HasCabin +FamilySize +FarePerPerson

Removed both Title and HasCabin.

**Public: 0.76076** ❌ — confirming Title is important

## Stacking Experiment (V9)

### Base Models (9 total)

| Model | CV Accuracy |
|---|---|
| CatBoost | 0.8339 |
| GradientBoosting | 0.8339 |
| LightGBM | 0.8260 |
| XGBoost | 0.8204 |
| LogisticRegression | 0.8182 |
| RandomForest | 0.8170 |
| ExtraTrees | 0.8013 |
| KNN | 0.7733 |
| SVC | 0.6925 |

### Stacking Setup
- OOF predictions for each base model (5-fold)
- Meta-model: RidgeClassifier(alpha=1.0)
- Drop base models with negative coefficients and refit

### Ridge Coefficients (after dropping negatives)

| Model | Weight | Share |
|---|---|---|
| GradientBoosting | +0.6406 | 29.1% |
| LogisticRegression | +0.5839 | 26.5% |
| LightGBM | +0.3588 | 16.3% |
| CatBoost | +0.3394 | 15.4% |
| RandomForest | +0.2725 | 12.4% |
| SVC | +0.0086 | 0.4% |

Dropped: ExtraTrees (-0.117), XGBoost (-0.014), KNN (-0.008)

Stacking OOF Accuracy: **0.8485**

**Public: 0.77033** — overfit despite OOF score

## Final Best Version

### Features (V2)
- **Ordinal**: Pclass, Title (5-level)
- **One-Hot**: Sex, Embarked
- **Numeric**: Age, SibSp, Parch, Fare, FamilySize
- **Dropped**: PassengerId, Ticket, Cabin, Name

### Model
- Single CatBoostClassifier (defaults), 5-fold CV
- CV Accuracy: **0.8339 ± 0.0078**
- **Public Score: 0.77751**

### Structure
```
.
├── input/
│   ├── train.csv
│   ├── test.csv
│   └── gender_submission.csv
├── output/
│   └── submission.csv
├── train.py              # single CatBoost model
├── stacking.py           # stacking experiment
└── docs/
    ├── optimization-log.md
    └── superpowers/
        ├── specs/
        └── plans/
```

## V10: Feature Engineering Overhaul

- Age imputation: RF(Pclass, Sex, Parch, SibSp) → global median
- Deck: Cabin first letter, A→1..G→7, T→0, U→-1, one-hot encoded
- Ticket_num: extract digits from Ticket string
- TicketGroup: count of same Ticket value (shared tickets)
- FamilyLabel: FamilySize bins → 1→1, 2-4→2, 5-7→1, 8+→0
- SelectKBest(k=20) per fold using mutual_info_classif
- 10-fold CV (was 5)
- Metrics: log_loss, accuracy, f1_score

### 10-Fold CV
- LogLoss: 0.5163 ± 0.1068
- Accuracy: **0.8507** ± 0.0227
- F1: 0.8047 ± 0.0359

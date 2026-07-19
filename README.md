# Titanic - Machine Learning from Disaster

[Kaggle Competition](https://www.kaggle.com/competitions/titanic) — Predict survival on the Titanic using passenger data.

**Best Public Score: 0.79904**

## Features

| Feature | Type | Encoding |
|---------|------|----------|
| Pclass | Ordinal | 1/2/3 |
| Sex | Nominal | One-hot |
| Embarked | Nominal | One-hot |
| Age | Numeric | Median imputation |
| SibSp | Numeric | — |
| Parch | Numeric | — |
| Fare | Numeric | Median imputation |
| Title | Nominal | One-hot (Mr/Miss/Mrs/Master/Rare) |
| FamilySize | Numeric | SibSp + Parch + 1 |

**Dropped:** PassengerId, Name, Ticket, Cabin

### Missing Value Rules
- Numeric: fill with median
- Categorical: fill with mode

## Model

- **Algorithm:** CatBoostClassifier (default parameters)
- **Early Stopping:** 50 rounds, eval_metric='Accuracy'
- **Class Weights:** Balanced
- **Validation:** Stratified 5-fold cross-validation
- **Prediction:** Average of 5 fold test probability predictions, threshold 0.5

## Surname Data Leak (Gray Area)

This solution uses a surname-based data leak technique. The Titanic dataset is randomly split **per passenger**, not per family, so the same family can appear in both train and test sets:

1. Extract surname from `Name`, count family size (`FamilyGroup`)
2. **Dead_List**: surnames where all women/children (Age≤16 or female) died in training
3. **Survived_List**: surnames where all adult males survived in training
4. For test passengers matching these lists, overwrite `Sex`, `Age`, `Title` to force the model toward the family's observed survival pattern

This is a **competition-specific trick** that exploits the train/test split not being stratified by family. It would not work in a real-world scenario.

## Project Structure

```
.
├── input/
│   ├── train.csv              # Training data (891 rows)
│   ├── test.csv               # Test data (418 rows)
│   └── gender_submission.csv
├── output/
│   └── submission.csv         # Generated predictions
├── docs/
│   └── optimization-log.md    # Full experiment log
├── train.py                   # Full pipeline (all features + Surname)
├── train_surname_only.py      # Minimal pipeline (Surname leak only)
├── .gitignore
└── README.md
```

## Usage

```bash
pip install pandas numpy scikit-learn catboost
python train.py                # Full feature set
# or
python train_surname_only.py   # Minimal version
```

Output: `output/submission.csv`

## Experiment History

| Version | Features | Public Score |
|---------|----------|-------------|
| V1 | Pclass, Sex, Embarked, Age, SibSp, Parch, Fare, Title | 0.77511 |
| V2 | +FamilySize | 0.77751 |
| V3 | +IsAlone | 0.77751 |
| V4 | +Deck | 0.77511 |
| V5 | +TicketType, +TicketGroupSize | 0.75598 |
| V6 | +FarePerPerson | 0.77511 |
| V7 | -Title, +HasCabin | 0.76794 |
| V8 | -Title, -HasCabin | 0.76076 |
| V9 | Stacking (9 models, Ridge meta) | 0.77033 |
| V10 | RF Age, Deck, Ticket, FamilyLabel, SelectKBest, 10-fold | 0.77751 |
| **V11** | **+Surname data leak** | **0.79904** |

Full details in [docs/optimization-log.md](docs/optimization-log.md).

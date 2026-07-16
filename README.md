# Titanic - Machine Learning from Disaster

[Kaggle Competition](https://www.kaggle.com/competitions/titanic) — Predict survival on the Titanic using passenger data.

**Best Public Score: 0.77751**

## Features

| Feature | Type | Encoding |
|---|---|---|
| Pclass | Ordinal | 1/2/3 (ordered) |
| Sex | Nominal | One-hot |
| Embarked | Nominal | One-hot |
| Age | Numeric | Median imputation |
| SibSp | Numeric | — |
| Parch | Numeric | — |
| Fare | Numeric | Median imputation |
| Title | Ordinal | Mrs(5) > Miss(4) > Master(3) > Rare(2) > Mr(1) |
| FamilySize | Numeric | SibSp + Parch + 1 |

**Dropped:** PassengerId, Name, Ticket, Cabin (77%+ missing)

### Missing Value Rules
- Ratio >= 50% → drop column
- Ratio < 50% → impute (numeric: median, categorical: mode)

## Model

- **Algorithm:** CatBoostClassifier (default parameters)
- **Early Stopping:** 50 rounds, eval_metric='Accuracy'
- **Class Weights:** Balanced
- **Validation:** Stratified 5-fold cross-validation
- **Prediction:** Average of 5 fold test probability predictions, threshold 0.5
- **CV Accuracy:** 0.8339 ± 0.0078

## Project Structure

```
.
├── input/
│   ├── train.csv           # Training data (891 rows)
│   ├── test.csv            # Test data (418 rows)
│   └── gender_submission.csv
├── output/
│   └── submission.csv      # Generated predictions
├── docs/
│   └── optimization-log.md  # Full experiment log
├── train.py                # Training pipeline
├── .gitignore
└── README.md
```

## Usage

```bash
pip install pandas numpy scikit-learn catboost
python train.py
```

Output: `output/submission.csv`

## Experiment History

| Version | Features | Public Score |
|---|---|---|
| V1 | Pclass, Sex, Embarked, Age, SibSp, Parch, Fare, Title | 0.77511 |
| **V2** | +FamilySize | **0.77751** |
| V3 | +IsAlone | 0.77751 |
| V4 | +Deck | 0.77511 |
| V5 | +TicketType, +TicketGroupSize | 0.75598 |
| V6 | +FarePerPerson | 0.77511 |
| V7 | -Title, +HasCabin | 0.76794 |
| V8 | -Title, -HasCabin | 0.76076 |
| V9 | Stacking (9 models, Ridge meta) | 0.77033 |

Full details in [docs/optimization-log.md](docs/optimization-log.md).

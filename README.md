# Titanic - Machine Learning from Disaster

[Kaggle Competition](https://www.kaggle.com/competitions/titanic) — Predict survival on the Titanic using passenger data.

**Best Public Score: 0.80143**

## Features

All original features are used directly — no manual feature engineering beyond cleaning:

| Feature | Type | How TF-DF handles it |
|---------|------|----------------------|
| Pclass | Numerical | — |
| Sex | Categorical | — |
| Age | Numerical | Missing → global imputation |
| SibSp | Numerical | — |
| Parch | Numerical | — |
| Fare | Numerical | — |
| Cabin | Categorical | Missing → treated as its own category |
| Embarked | Categorical | — |
| Name | Categorical Set | Split into tokens, tree asks "contains 'Mr'?" |
| Ticket_item | Categorical | Prefix ("PC", "CA", "NONE"... ) |
| Ticket_number | Categorical | Numeric part, pruned by min_vocab_frequency |

**No manual encoding, no imputation strategy, no feature selection.**

## Model

- **Algorithm:** TensorFlow Decision Forests `GradientBoostedTreesModel`
- **honest=True:** Each tree uses separate data for structure learning vs leaf value computation — prevents overfitting
- **Ensemble:** 100 models with different random seeds, probability averaged
- **No data leakage:** Uses standard Titanic dataset, no external data sources

## Key Techniques

| Technique | Why it helps |
|-----------|-------------|
| 100-model ensemble | Reduces variance, more stable than CV fold averaging |
| honest=True | Structure and leaf values from different data → less overfit |
| SPARSE_OBLIQUE split | Multi-feature linear splits (not axis-aligned) |
| Name tokenization | TF-DF natively learns title + surname patterns from text |

## Project Structure

```
.
├── input/
│   ├── train.csv              # 891 rows
│   ├── test.csv               # 418 rows
│   └── gender_submission.csv
├── output/
│   └── submission.csv         # Generated predictions
├── train.py                   # TF-DF 100-ensemble training pipeline
├── .gitignore
└── README.md
```

## Usage

```bash
pip install tensorflow tensorflow-decision-forests pandas numpy
python train.py
```

Output: `output/submission.csv`

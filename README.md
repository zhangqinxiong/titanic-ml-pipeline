# Titanic - Machine Learning from Disaster

[Kaggle Competition](https://www.kaggle.com/competitions/titanic) — Predict survival on the Titanic using passenger data.

**Best Public Score: 0.80143**

## Overview

This solution uses **TensorFlow Decision Forests** with a 100-model ensemble and the `honest=True` mechanism to prevent overfitting on the small training set (891 rows). No external data, no data leakage, no manual feature engineering.

## Why TF-DF instead of CatBoost/XGBoost?

On small datasets (891 rows), gradient boosted trees easily overfit — the model memorizes training noise and fails to generalize. CatBoost's cross-validation accuracy looked great (0.8339) but the public LB was only 0.77751, a **5.6% gap**.

TF-DF's `honest=True` mechanism closes this gap:

| Method | Internal Validation | Public LB | Gap |
|--------|-------------------|-----------|-----|
| CatBoost 5-fold CV | 0.8339 | 0.77751 | -5.6% |
| TF-DF 100-ensemble | ~0.82 | **0.80143** | -1.8% |

## Key Techniques

### honest=True

Normally, a decision tree uses **all training data** to both:
1. Find optimal splits (tree structure)
2. Compute leaf values (predictions)

This double-dipping causes overfitting — the same noise that chose a split also biases the leaf values.

`honest=True` splits the data **per tree**:

```
Training data (891 rows)
  ├── ~90% used for training
  │     ├── ~70% → find splits (structure learning)
  │     └── ~30% → compute leaf values (honest estimation)
  └── ~10% held out for early stopping
```

Structure and leaf values come from **different rows**, so leaf values aren't biased by the split selection. Each tree individually is weaker, but 100 honest trees ensemble to a **more robust** model.

### SPARSE_OBLIQUE Splits

Traditional decision trees split on a single feature:

```
Age < 30 → left child
Age ≥ 30 → right child
```

Oblique splits use a **linear combination of features**:

```
0.7 × Age + 0.3 × Fare < 25 → left child
0.7 × Age + 0.3 × Fare ≥ 25 → right child
```

This captures interactions (e.g., "young but paid high fare" vs "old but paid low fare") in a single split instead of requiring multiple tree levels.

### Name Tokenization

TF-DF natively supports `CATEGORICAL_SET` features — string token lists. The Name column is split into tokens:

```
"Braund, Mr. Owen Harris" → ["Braund", "Mr", "Owen", "Harris"]
```

The tree can then ask: "Does Name contain 'Mr'?" or "Does Name contain 'Braund'?" — automatically learning the same signal that manual Title extraction and Surname leak would provide, but without any data leakage.

### 100-Model Ensemble

100 GradientBoostedTrees models trained with different `random_seed` values. Test probabilities are averaged. This reduces variance far more than 5-fold CV averaging (5 models vs 100 models).

## Features

All original features are passed to the model without manual encoding or imputation:

| Feature | TF-DF Type | Notes |
|---------|-----------|-------|
| Pclass | Numerical | 1, 2, 3 |
| Sex | Categorical | male / female |
| Age | Numerical | Missing → global imputation |
| SibSp | Numerical | Siblings / spouses aboard |
| Parch | Numerical | Parents / children aboard |
| Fare | Numerical | Missing → global imputation |
| Cabin | Categorical | Missing → treated as own category "nan" |
| Embarked | Categorical | S, C, Q |
| Name | Categorical Set | Tokenized → learned title + surname patterns |
| Ticket_item | Categorical | Ticket prefix (PC, CA, STON/O, NONE...) |
| Ticket_number | Categorical | Ticket numeric part (pruned by min frequency) |

**Dropped during preprocessing:** PassengerId, Ticket (split into item + number)

## Usage

### Install

```bash
pip install tensorflow tensorflow-decision-forests pandas numpy
```

### Run

```bash
python train.py
```

Output: `output/submission.csv`

### Expected Runtime

- Single model: ~10 seconds (CPU)
- 100-model ensemble: ~15-20 minutes (CPU, 16 threads)

## Project Structure

```
.
├── input/
│   ├── train.csv              # Training data (891 rows)
│   ├── test.csv               # Test data (418 rows)
│   └── gender_submission.csv
├── output/
│   └── submission.csv         # Generated predictions
├── train.py                   # TF-DF training pipeline
├── .gitignore
└── README.md
```

## Experiment History

| Version | Method | Score | Notes |
|---------|--------|-------|-------|
| V1 | CatBoost + Title + FamilySize | 0.77751 | Baseline |
| V2-V10 | Various feature engineering | 0.77033-0.77751 | Marginal changes |
| V11 | Surname data leak | **0.79904** | Gray area — used train labels |
| **V12** | **TF-DF 100-ensemble honest** | **0.80143** | **Clean, no leak** |

## Disclaimer

This solution is based on [this Kaggle notebook](https://www.kaggle.com/code/gusthema/titanic-competition-w-tensorflow-decision-forests) by gusthema. The implementation has been ported to a standalone Python script with detailed comments.

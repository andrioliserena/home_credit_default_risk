# Home Credit Default Risk

This project explores how machine-learning models can estimate the risk of a
loan applicant experiencing payment difficulties. It covers exploratory data
analysis, feature preparation, model comparison, and evaluation.

## Project workflow

1. Split the data into training, validation, and test sets.
2. Check data quality, missing values, target imbalance, unusual values, and
   relationships between features.
3. Clean selected category and employment fields, and create features such as
   credit-to-income and external-score aggregates.
4. Train logistic regression as a baseline, then compare tree-based models.
   LightGBM is tuned with Optuna; XGBoost is included as a comparison.
5. Evaluate discrimination and probability quality with ROC AUC, precision-
   recall AUC, Brier score, calibration plots, and risk groups. The held-out
   test split is reserved for the final evaluation.

## Project files

- [EDA and Modeling notebook](EDA_and_Modeling.ipynb) — analysis, feature
  preparation, model training, comparison, and interpretation.
- [Project presentation](Home%20Credit%20who%20can%20we%20safely%20lend%20to.pdf)
  — summary of the project and findings.
- [LightGBM tuning script](tune_lightgbm.py) — repeatable Optuna search using
  the same preparation and validation approach as the notebook.

## Run locally

The source dataset is not included in this repository. It contains applicant-
level financial records, so it has been left out for data privacy and security
and to avoid redistributing it outside its official usage terms.

To reproduce the analysis, create or sign in to a Kaggle account, review and
accept the rules for the
[Home Credit Default Risk competition](https://www.kaggle.com/competitions/home-credit-default-risk/data),
then download `application_train.csv` from its Data tab. Google sign-in may
be available for Kaggle accounts, but the dataset and its rules are provided
by Kaggle.

Install the project dependencies with `uv sync`, then place the downloaded
file at `data/application_train.csv`. Open the notebook in Jupyter. To run the
LightGBM search from a terminal:

```bash
uv run python tune_lightgbm.py --trials 100
```

Tuning evaluates configurations on the validation split; those scores are used
for model selection and should not be treated as an unbiased final estimate.

## Data handling

This repository contains project code and aggregate analysis, not row-level
applicant records, identifiers, or predictions. Keep downloaded data local,
follow the competition's usage rules, and do not commit or redistribute the
dataset. CSV files, spreadsheets, and common dataset formats are ignored by
Git.

# Predict Insurance Costs

A linear regression model that predicts medical insurance charges based on personal health and demographic factors.

## Dataset

Uses the [Medical Cost Personal Dataset](https://www.kaggle.com/datasets/mirichoi0218/insurance) containing 1,338 records with the following features:

- `age` - Age of primary beneficiary
- `sex` - Gender (male/female)
- `bmi` - Body Mass Index
- `children` - Number of dependents covered
- `smoker` - Smoking status (yes/no)
- `region` - US region (northeast, southeast, southwest, northwest)

Target: `charges` - Annual insurance charges in dollars

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

## Usage

```bash
uv run python main.py
```

The script will:
1. Download the dataset if not present
2. Train a linear regression model (80/20 train/test split)
3. Print evaluation metrics (R², MAE, RMSE)
4. Save the trained model to `billing_model.pkl`

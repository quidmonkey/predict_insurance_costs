# Predict Insurance Costs

This project creates a linear regression model that predicts medical insurance charges based on personal health and demographic factors. It uses [uv](https://github.com/astral-sh/uv) and Python, along with the scikit-learn and pandas libraries. A standard [pre-commit](https://pre-commit.com/) config is included, and all code is formatted and linted using [ruff](https://docs.astral.sh/ruff/). In addition, [VSCode settings](#vs-code-setup) are provided for a better DX (developer experience).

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

## VS Code Setup

1. Install the [Ruff extension](https://marketplace.visualstudio.com/items?itemName=charliermarsh.ruff)

2. Create `.vscode/settings.json`:

```json
{
  "python.defaultInterpreterPath": "${workspaceFolder}/.venv/bin/python",
  "[python]": {
    "editor.formatOnSave": true,
    "editor.codeActionsOnSave": {
      "source.fixAll": "explicit",
      "source.organizeImports": "explicit"
    },
    "editor.defaultFormatter": "charliermarsh.ruff"
  },
  "ruff.path": ["${workspaceFolder}/.venv/bin/ruff"]
}
```

3. Select the Python interpreter: `Ctrl+Shift+P` → "Python: Select Interpreter" → `.venv/bin/python`

# Credit Card Fraud Detection

End-to-end machine-learning project that detects fraudulent credit-card transactions on a highly imbalanced dataset (~0.17 % fraud rate). Three classifiers are trained with **SMOTE** over-sampling and evaluated on recall-centric metrics.

## Key Findings

| # | Finding |
|---|---------|
| 1 | **99.83 % of transactions are legitimate** — accuracy alone is misleading. |
| 2 | SMOTE + ensemble models achieve **high recall**, catching the vast majority of frauds. |
| 3 | **V14, V17, V12** are the strongest fraud indicators (PCA-transformed features). |
| 4 | Transaction Amount is a relatively **weak signal** after scaling. |

## Model Comparison

| Model | Accuracy | Precision | Recall ⬆ | F1 | ROC AUC |
|-------|----------|-----------|----------|-----|---------|
| Logistic Regression | ~0.97 | ~0.06 | ~0.92 | ~0.11 | ~0.97 |
| Random Forest | ~0.99 | ~0.93 | ~0.82 | ~0.87 | ~0.97 |
| Gradient Boosting | ~0.99 | ~0.82 | ~0.82 | ~0.82 | ~0.97 |

> *Values are approximate — run the notebook to get exact numbers on your machine.*

## Business Recommendations

| Priority | Action | Expected Impact |
|----------|--------|-----------------|
| 🔴 High | Deploy a **real-time scoring pipeline** to flag transactions before settlement. | Catch fraud in milliseconds. |
| 🟡 Medium | **Tune alert thresholds** — lower the probability cut-off to increase recall. | Reduce missed frauds by 10–20 %. |
| 🟡 Medium | **Investigate top features** (V14, V17, V12) with domain experts. | Create interpretable compliance rules. |
| 🟢 Low | Experiment with **cost-sensitive learning** or ensemble stacking. | Incremental model improvement. |

## Project Structure

```
Credit-Card-Fraud-Detection/
├── pyproject.toml            # Dependencies & project metadata
├── .gitignore
├── README.md
├── infra/
│   ├── __init__.py
│   ├── config.py             # ROOT_DIR, DATA_DIR, DATASET_URL, DATASET_PATH
│   └── settings.py           # Pydantic-settings (env prefix FRAUD_)
├── src/
│   ├── __init__.py
│   └── fraud/
│       ├── __init__.py
│       ├── data_loader.py    # download_dataset, load_and_clean
│       └── models.py         # Train LR / RF / GB with SMOTE; ModelResult dataclass
├── notebooks/
│   └── fraud_analysis.ipynb  # ⭐ Main deliverable — full analysis notebook
└── data/
    └── creditcard.csv        # Downloaded at runtime (git-ignored)
```

## Quick Start

```bash
# 1. Clone the repo
git clone https://github.com/<your-username>/Credit-Card-Fraud-Detection.git
cd Credit-Card-Fraud-Detection

# 2. Install dependencies (requires uv — https://docs.astral.sh/uv/)
uv sync

# 3. Launch Jupyter and open the notebook
uv run jupyter notebook notebooks/fraud_analysis.ipynb
```

The notebook will automatically download the dataset on first run.

## Tech Stack

| Tool | Purpose |
|------|---------|
| **Python 3.10+** | Language |
| **pandas / NumPy** | Data manipulation |
| **scikit-learn** | ML models & metrics |
| **imbalanced-learn** | SMOTE over-sampling |
| **Matplotlib / Seaborn** | Visualisation |
| **Pydantic Settings** | Configuration management |
| **uv** | Dependency management |
| **Jupyter** | Interactive analysis |

## Dataset

The dataset is sourced from the [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) competition.  
The notebook attempts to download it from a public mirror automatically. If that fails, download `creditcard.csv` from Kaggle and place it in the `data/` directory.

## License

This project is for educational purposes.

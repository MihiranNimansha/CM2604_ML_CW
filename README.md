# Telco Customer Churn: KNN, Logistic Regression and Random Forest

CM2604 Machine Learning, Coursework Part 01 (2026/27). Individual work by M.M.N Samaraweera (RGU ID 2522866).

Binary classification of customer churn on the public *Telco Customer Churn* dataset (7,043 customers, 21 columns).
The work covers exploratory data analysis, data cleaning, pre-processing, three models (KNN, Logistic Regression,
Random Forest) each with default hyperparameters (Setting A) and tuned hyperparameters (Setting B), evaluation, and a simple fairness check.

## Repository layout

| Path | Contents |
|---|---|
| `notebooks/01_data_loading_and_cleaning.ipynb` | Loading the data, first look, cleaning |
| `notebooks/02_eda.ipynb` | Exploratory data analysis and visualisation (Task 1) |
| `notebooks/03_preprocessing_and_split.ipynb` | Feature engineering, encoding, train/test split, dummy baseline |
| `notebooks/04_models_and_tuning.ipynb` | Setting A (default) and Setting B (GridSearchCV) for the three models |
| `notebooks/05_evaluation_and_model_selection.ipynb` | Metrics, confusion matrices, ROC curves, final model, feature importance |
| `notebooks/06_ai_ethics_and_results.ipynb` | Fairness check of the final model (Task 3) |
| `figures/` | The seven charts produced by the notebooks (PNG) |
| `data/WA_Fn-UseC_-Telco-Customer-Churn.csv` | Dataset (public, Kaggle / IBM sample data) |

## Requirements

Python 3 with these packages:

```
numpy
pandas
scikit-learn
matplotlib
seaborn
jupyter
```

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install numpy pandas scikit-learn matplotlib seaborn jupyter
jupyter notebook
```

Open the `notebooks/` folder and run the six notebooks in order, `01` to `06`. They pass data to each other through files they create
(`data/processed/`, `models/`, `results/`), which are not stored in Git and are recreated when the notebooks run. The charts are saved to `figures/`, and the PNGs are included here.
All random operations use `RANDOM_STATE = 42`. The hyperparameter search in notebook 04 takes a few minutes on a laptop.

## Results

Final model: tuned Random Forest (Setting B). On the held-out test set (1,409 customers, 374 churners) it reaches accuracy 0.755, precision 0.526, recall 0.789, F1 0.631 and ROC-AUC 0.846. Its 5-fold cross-validated F1 is 0.639.
The full comparison of the three models in both settings is in notebook 05.

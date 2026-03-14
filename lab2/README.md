# Lab 2 — Breast Cancer Diagnosis Prediction

## Overview
End-to-end MLflow experiment tracking for a **binary classification** task — predicting whether a breast tumor is malignant or benign.

## Dataset
- **Source:** `sklearn.datasets.load_breast_cancer`
- **Records:** 569 patient records
- **Features:** 30 (cell nucleus measurements — radius, texture, perimeter, area, smoothness, etc.)
- **Target:** 0 = Benign, 1 = Malignant
- **Class balance:** ~37% malignant, ~63% benign

## Files
| File | Description |
|---|---|
| `lab2_starter.ipynb` | Full lab — 4 models, hyperopt tuning, model registry, Streamlit dashboard |
| `dashboard.py` | Streamlit dashboard (auto-generated when notebook is run) |
| `requirements.txt` | Python dependencies |

## MLflow Concepts Covered
| Concept | Description |
|---|---|
| Experiment tracking | All runs logged under `breast_cancer_classification` |
| Multi-model comparison | RF, XGBoost, Logistic Regression, Gradient Boosting |
| Artifact logging | Confusion matrix, ROC curve, feature importance plots |
| Hyperopt tuning | 20-trial TPE search with nested MLflow runs |
| Model signature | Input/output schema on all models |
| Model Registry | Register → Production workflow |
| Batch inference | Full test set prediction from production model |
| Real-time serving | REST API via `mlflow models serve` |
| Streamlit dashboard | Interactive UI for real-time predictions |

## Models Trained
| Model | Description |
|---|---|
| RandomForest (baseline) | Untuned, n_estimators=10 |
| Logistic Regression | L2 regularization |
| Gradient Boosting | 100 estimators |
| XGBoost | 100 estimators |
| **Tuned RandomForest** | Hyperopt-optimized (20 trials) |

## Setup & Run
```bash
# Install dependencies
pip install -r requirements.txt

# Run notebook
jupyter notebook lab2_starter.ipynb

# Launch MLflow UI
mlflow ui --port=5003
# Open http://127.0.0.1:5003

# Serve production model
mlflow models serve -m models:/breast_cancer_classifier/production -h 0.0.0.0 -p 5001

# Launch Streamlit dashboard
streamlit run dashboard.py
```

## Results
| Model | AUC | F1 | Recall |
|---|---|---|---|
| RandomForest (baseline) | ~0.97 | ~0.95 | ~0.94 |
| Logistic Regression | ~0.99 | ~0.97 | ~0.97 |
| Gradient Boosting | ~0.98 | ~0.96 | ~0.95 |
| XGBoost | ~0.99 | ~0.97 | ~0.96 |
| **Tuned RandomForest** | **~0.99** | **~0.97** | **~0.97** |

## Key Insight
In medical diagnosis, **recall (sensitivity)** is the most critical metric — a false negative (missing a malignant tumor) is far more dangerous than a false positive. This lab explicitly tracks and optimizes recall alongside AUC.

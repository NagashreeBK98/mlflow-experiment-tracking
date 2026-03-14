# Lab 1 — California Housing Price Prediction

## Overview
End-to-end MLflow experiment tracking for a **regression** task — predicting median house prices in California.

## Dataset
- **Source:** `sklearn.datasets.fetch_california_housing`
- **Records:** 20,640
- **Features:** 8 (MedInc, HouseAge, AveRooms, AveBedrms, Population, AveOccup, Latitude, Longitude)
- **Target:** Median house value ($100,000s)

## Files
| File | Description |
|---|---|
| `lab1_california_housing.ipynb` | ElasticNet model with manual MLflow logging |
| `lab1_starter.ipynb` | Full lab — autologging, LinearRegression, RandomForest, model serving |
| `requirements.txt` | Python dependencies |

## MLflow Concepts Covered
| Concept | Description |
|---|---|
| `mlflow.autolog()` | Automatically log params, metrics, model |
| Manual logging | `log_param`, `log_metric`, `log_artifact` |
| Model signature | Input/output schema validation |
| Model Registry | Register and promote model to Production |
| Model serving | REST API with `mlflow models serve` |

## Models Trained
- **LinearRegression** — baseline with autologging
- **RandomForestRegressor** — autologging with experiment tracking
- **ElasticNet** — manual logging with alpha/l1_ratio params

## Setup & Run
```bash
# Install dependencies
pip install -r requirements.txt

# Run notebook
jupyter notebook lab1_starter.ipynb

# Launch MLflow UI
mlflow ui --port=5003
# Open http://127.0.0.1:5003

# Serve production model
mlflow models serve -m models:/ElasticNetCaliforniaHousing/production -h 0.0.0.0 -p 5001
```

## Results
| Model | RMSE | MAE | R² |
|---|---|---|---|
| ElasticNet (alpha=0.5) | ~0.84 | ~0.63 | ~0.48 |
| LinearRegression | ~0.73 | ~0.53 | ~0.60 |
| RandomForest | ~0.51 | ~0.33 | ~0.79 |

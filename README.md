# mlflow-experiment-tracking

End-to-end MLflow experiment tracking labs for regression and classification tasks.

## Labs Overview

| Lab | Dataset | Task | Key Concepts |
|---|---|---|---|
| **Lab 1** | California Housing | Regression | Autologging, ElasticNet, LinearRegression, RandomForest, Model Registry, Serving |
| **Lab 2** | Breast Cancer Wisconsin | Classification | 4 Models, Hyperopt Tuning, Confusion Matrix, ROC Curve, Model Registry, Streamlit Dashboard |

---

## Lab 1 — California Housing Price Prediction

Predicting median house values in California using MLflow experiment tracking.

**Models:** ElasticNet, LinearRegression, RandomForestRegressor  
**MLflow Features:** Autologging, manual logging, model signature, model registry, REST serving

```bash
cd lab1
pip install -r requirements.txt
jupyter notebook lab1_starter.ipynb
mlflow ui --port=5003
```

---

## Lab 2 — Breast Cancer Diagnosis Prediction

Predicting whether a tumor is malignant or benign using multiple models and hyperparameter tuning.

**Models:** RandomForest, XGBoost, Logistic Regression, Gradient Boosting  
**MLflow Features:** Multi-model comparison, hyperopt tuning, artifact logging, model registry, Streamlit dashboard

```bash
cd lab2
pip install -r requirements.txt
jupyter notebook lab2_starter.ipynb
mlflow ui --port=5003
streamlit run dashboard.py
```

---

## Repository Structure

```
mlflow-experiment-tracking/
├── .gitignore
├── README.md
├── lab1/
│   ├── lab1_california_housing.ipynb
│   ├── lab1_starter.ipynb
│   ├── requirements.txt
│   └── README.md
└── lab2/
    ├── lab2_starter.ipynb
    ├── dashboard.py
    ├── requirements.txt
    └── README.md
```

---

## Setup

```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/mlflow-experiment-tracking
cd mlflow-experiment-tracking

# Create virtual environment
python -m venv mlops-env
source mlops-env/bin/activate

# Install dependencies
pip install -r lab1/requirements.txt
pip install -r lab2/requirements.txt
```

---

## Tools & Technologies
- **MLflow** — Experiment tracking, model registry, serving
- **scikit-learn** — ML models and preprocessing
- **XGBoost** — Gradient boosted trees
- **Hyperopt** — Bayesian hyperparameter tuning
- **Streamlit** — Interactive prediction dashboard
- **Python 3.9+**

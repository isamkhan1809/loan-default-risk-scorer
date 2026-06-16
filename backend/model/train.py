"""
Standalone training script.
Run: python train.py
Saves loan_model.pkl in the same directory.
"""

import os
import pickle
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, classification_report
import shap

MODEL_PATH = os.path.join(os.path.dirname(__file__), "loan_model.pkl")


def generate_synthetic_data(n: int = 5000, seed: int = 42) -> pd.DataFrame:
    np.random.seed(seed)

    loan_amount = np.random.uniform(1000, 50000, n)
    annual_income = np.random.uniform(20000, 200000, n)
    dti = np.random.uniform(0, 50, n)
    credit_score = np.random.uniform(580, 850, n)
    employment_years = np.random.uniform(0, 30, n)
    home_ownership = np.random.choice([0, 1, 2], n)   # RENT=0, OWN=1, MORTGAGE=2
    purpose = np.random.choice([0, 1, 2, 3], n)        # debt_consolidation=0, credit_card=1, home_improvement=2, other=3
    interest_rate = np.random.uniform(5, 30, n)
    delinquencies = np.random.randint(0, 6, n)
    open_accounts = np.random.randint(2, 21, n)

    log_odds = (
        -2.0
        + 0.00003 * loan_amount
        - 0.000008 * annual_income
        + 0.06 * dti
        - 0.008 * credit_score
        - 0.03 * employment_years
        - 0.2 * home_ownership
        + 0.1 * purpose
        + 0.07 * interest_rate
        + 0.4 * delinquencies
        - 0.02 * open_accounts
        + np.random.normal(0, 0.5, n)
    )
    prob = 1 / (1 + np.exp(-log_odds))
    default = (np.random.uniform(0, 1, n) < prob).astype(int)

    return pd.DataFrame({
        "loan_amount": loan_amount,
        "annual_income": annual_income,
        "dti": dti,
        "credit_score": credit_score,
        "employment_years": employment_years,
        "home_ownership": home_ownership,
        "purpose": purpose,
        "interest_rate": interest_rate,
        "delinquencies": delinquencies,
        "open_accounts": open_accounts,
        "default": default,
    })


def train():
    print("Generating synthetic LendingClub-style data (n=5000)...")
    df = generate_synthetic_data(5000)
    print(f"Default rate: {df['default'].mean():.2%}")

    features = [
        "loan_amount", "annual_income", "dti", "credit_score",
        "employment_years", "home_ownership", "purpose",
        "interest_rate", "delinquencies", "open_accounts",
    ]
    X = df[features].values
    y = df["default"].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    print(f"Train size: {len(X_train)}  |  Test size: {len(X_test)}")

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)

    print("Training XGBoostClassifier...")
    model = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=42,
    )
    model.fit(
        X_train_sc, y_train,
        eval_set=[(X_test_sc, y_test)],
        verbose=50,
    )

    y_prob = model.predict_proba(X_test_sc)[:, 1]
    auc = roc_auc_score(y_test, y_prob)
    print(f"\nROC-AUC on test set: {auc:.4f}")
    print(classification_report(y_test, (y_prob > 0.5).astype(int)))

    print("Building SHAP TreeExplainer...")
    explainer = shap.TreeExplainer(model)

    bundle = {
        "model": model,
        "scaler": scaler,
        "features": features,
        "explainer": explainer,
    }
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(bundle, f)
    print(f"\nModel bundle saved -> {MODEL_PATH}")


if __name__ == "__main__":
    train()

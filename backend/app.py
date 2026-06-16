import os
import pickle
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model", "loan_model.pkl")

model = None
scaler = None
feature_names = None
explainer = None


def generate_synthetic_data(n=5000):
    np.random.seed(42)
    loan_amount = np.random.uniform(1000, 50000, n)
    annual_income = np.random.uniform(20000, 200000, n)
    dti = np.random.uniform(0, 50, n)
    credit_score = np.random.uniform(580, 850, n)
    employment_years = np.random.uniform(0, 30, n)
    home_ownership = np.random.choice([0, 1, 2], n)  # RENT=0, OWN=1, MORTGAGE=2
    purpose = np.random.choice([0, 1, 2, 3], n)  # debt_consolidation=0, credit_card=1, home_improvement=2, other=3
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

    df = pd.DataFrame({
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
    return df


def train_and_save_model():
    from xgboost import XGBClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split
    import shap

    print("Training model on synthetic data...")
    df = generate_synthetic_data(5000)

    features = [
        "loan_amount", "annual_income", "dti", "credit_score",
        "employment_years", "home_ownership", "purpose",
        "interest_rate", "delinquencies", "open_accounts",
    ]
    X = df[features].values
    y = df["default"].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    sc = StandardScaler()
    X_train_sc = sc.fit_transform(X_train)
    X_test_sc = sc.transform(X_test)

    clf = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=42,
    )
    clf.fit(X_train_sc, y_train)

    exp = shap.TreeExplainer(clf)

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump({"model": clf, "scaler": sc, "features": features, "explainer": exp}, f)

    print(f"Model saved to {MODEL_PATH}")
    return clf, sc, features, exp


def load_or_train():
    global model, scaler, feature_names, explainer
    if os.path.exists(MODEL_PATH):
        print("Loading existing model...")
        with open(MODEL_PATH, "rb") as f:
            bundle = pickle.load(f)
        model = bundle["model"]
        scaler = bundle["scaler"]
        feature_names = bundle["features"]
        explainer = bundle["explainer"]
    else:
        model, scaler, feature_names, explainer = train_and_save_model()


def score_to_grade(prob):
    if prob < 0.10:
        return "A"
    elif prob < 0.20:
        return "B"
    elif prob < 0.35:
        return "C"
    elif prob < 0.50:
        return "D"
    elif prob < 0.65:
        return "E"
    else:
        return "F"


def grade_recommendation(grade):
    recs = {
        "A": "Excellent credit profile. Very low default risk. Approve with best available rate.",
        "B": "Good credit profile. Low default risk. Approve with standard rates.",
        "C": "Fair credit profile. Moderate risk. Consider approval with higher rate or co-signer.",
        "D": "Below-average profile. Elevated risk. Recommend stricter terms or collateral.",
        "E": "Poor credit profile. High default risk. Decline or require significant collateral.",
        "F": "Very poor credit profile. Very high default risk. Strongly recommend decline.",
    }
    return recs.get(grade, "")


HOME_OWNERSHIP_MAP = {"RENT": 0, "OWN": 1, "MORTGAGE": 2}
PURPOSE_MAP = {"debt_consolidation": 0, "credit_card": 1, "home_improvement": 2, "other": 3}


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model_loaded": model is not None})


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True)

    try:
        home_ownership_raw = data.get("home_ownership", "RENT")
        purpose_raw = data.get("purpose", "other")

        features_vec = [
            float(data["loan_amount"]),
            float(data["annual_income"]),
            float(data["dti"]),
            float(data["credit_score"]),
            float(data["employment_years"]),
            float(HOME_OWNERSHIP_MAP.get(home_ownership_raw, 0)),
            float(PURPOSE_MAP.get(purpose_raw, 3)),
            float(data["interest_rate"]),
            float(data["delinquencies"]),
            float(data["open_accounts"]),
        ]
    except (KeyError, ValueError) as e:
        return jsonify({"error": f"Missing or invalid field: {e}"}), 400

    X = np.array([features_vec])
    X_sc = scaler.transform(X)

    prob = float(model.predict_proba(X_sc)[0][1])
    grade = score_to_grade(prob)
    recommendation = grade_recommendation(grade)

    shap_values = explainer.shap_values(X_sc)
    if isinstance(shap_values, list):
        sv = shap_values[1][0]
    else:
        sv = shap_values[0]

    shap_list = [
        {"feature": feature_names[i], "value": float(sv[i]), "raw": features_vec[i]}
        for i in range(len(feature_names))
    ]
    shap_list_sorted = sorted(shap_list, key=lambda x: abs(x["value"]), reverse=True)[:8]

    return jsonify({
        "risk_score": round(prob * 100, 2),
        "grade": grade,
        "recommendation": recommendation,
        "shap_values": shap_list_sorted,
        "default_probability": round(prob, 4),
    })


if __name__ == "__main__":
    load_or_train()
    app.run(debug=True, port=5000)
else:
    load_or_train()

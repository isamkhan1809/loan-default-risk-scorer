<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&height=200&color=gradient&customColorList=6,8,12,14,20&text=Loan%20Default%20Risk%20Scorer&fontColor=ffffff&fontSize=36&fontAlignY=38&desc=XGBoost%20%C2%B7%20SHAP%20Explainability%20%C2%B7%20Credit%20Grade%20A%E2%80%93F&descAlignY=60&descSize=16" width="100%" alt="banner" />

<br/>

[![Typing SVG](https://readme-typing-svg.demolab.com?font=JetBrains+Mono&weight=600&size=22&pause=1000&color=9333EA&center=true&vCenter=true&width=600&lines=Loan+Default+Risk+Scorer;XGBoost+%2B+SHAP+Explainability;Credit+Risk+Assessment+%7C+Grade+A%E2%80%93F;Flask+%7C+React+%7C+scikit-learn)](https://git.io/typing-svg)

<br/>

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.x-000000?style=flat-square&logo=flask&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.x-189AB4?style=flat-square&logo=xgboost&logoColor=white)
![React](https://img.shields.io/badge/React-18-61DAFB?style=flat-square&logo=react&logoColor=black)
![Vite](https://img.shields.io/badge/Vite-4.x-646CFF?style=flat-square&logo=vite&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-9333EA?style=flat-square)

</div>

---

## Overview

**Loan Default Risk Scorer** is a full-stack AI application that predicts the probability of a loan applicant defaulting. It combines a gradient-boosted decision tree (XGBoost) trained on LendingClub-style synthetic data with SHAP values for transparent, explainable predictions — surfaced through a clean dark-themed React interface.

Submit a loan application, get an instant risk score (0–100%), a credit grade (A–F), top 8 feature impacts visualized as a SHAP waterfall bar chart, and a plain-English recommendation.

---

## Features

- **XGBoost classifier** trained on 5,000 synthetic LendingClub-style records
- **SHAP TreeExplainer** for per-prediction feature attribution
- **Risk Gauge** — animated SVG arc showing default probability
- **Credit Grade A–F** with color-coded badge and label
- **SHAP Waterfall Bar Chart** — top 8 features, red = increases risk, green = reduces risk
- **Plain-English Recommendation** — actionable underwriting guidance
- **Auto-train on startup** — model trains automatically if `loan_model.pkl` is missing
- **Fully dark UI** — `#0d1117` base, `#9333ea` purple accent, Inter + JetBrains Mono fonts
- **CORS-enabled Flask API** — decoupled backend, Vite proxy for local dev

---

## Risk Grades

| Grade | Default Probability | Risk Level | Color |
|-------|--------------------|--------------------|-------|
| **A** | < 10% | Excellent | Green |
| **B** | 10% – 20% | Good | Lime |
| **C** | 20% – 35% | Fair | Yellow |
| **D** | 35% – 50% | Below Average | Orange |
| **E** | 50% – 65% | Poor | Red |
| **F** | > 65% | Very Poor | Dark Red |

---

## Feature Engineering

The model uses 10 LendingClub-style features:

| Feature | Range | Description |
|---------|-------|-------------|
| `loan_amount` | $1,000 – $50,000 | Requested loan amount |
| `annual_income` | $20,000 – $200,000 | Applicant annual income |
| `dti` | 0 – 50% | Debt-to-income ratio |
| `credit_score` | 580 – 850 | FICO credit score |
| `employment_years` | 0 – 30 | Years of employment |
| `home_ownership` | RENT / OWN / MORTGAGE | Housing situation |
| `purpose` | 4 categories | Reason for the loan |
| `interest_rate` | 5% – 30% | Loan interest rate |
| `delinquencies` | 0 – 5 | Delinquencies in past 2 years |
| `open_accounts` | 2 – 20 | Number of open credit lines |

The synthetic default labels are generated logistically from a weighted combination of these features with Gaussian noise, producing realistic class imbalance.

---

## Quick Start

### Backend

```bash
cd backend
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py          # Trains model on first run, then serves on :5000
```

To pre-train only:

```bash
python model/train.py
```

### Frontend

```bash
cd frontend
npm install
npm run dev            # Starts on http://localhost:3000
```

Open [http://localhost:3000](http://localhost:3000), fill in the loan details, and click **Assess Default Risk**.

### API

```bash
# Health check
curl http://localhost:5000/health

# Predict
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "loan_amount": 15000,
    "annual_income": 65000,
    "dti": 18,
    "credit_score": 700,
    "employment_years": 5,
    "home_ownership": "RENT",
    "purpose": "debt_consolidation",
    "interest_rate": 12,
    "delinquencies": 0,
    "open_accounts": 8
  }'
```

**Response:**

```json
{
  "risk_score": 23.4,
  "grade": "C",
  "default_probability": 0.2340,
  "recommendation": "Fair credit profile. Moderate risk. Consider approval with higher rate or co-signer.",
  "shap_values": [
    { "feature": "credit_score", "value": -0.182, "raw": 700 },
    { "feature": "dti",          "value":  0.134, "raw": 18  },
    ...
  ]
}
```

---

## Tech Stack

<div align="center">

[![skillicons](https://skillicons.dev/icons?i=python,flask,react,vite,js,css,html&theme=dark)](https://skillicons.dev)

</div>

| Layer | Technology |
|-------|-----------|
| Backend | Python 3.10+, Flask, Flask-CORS |
| ML Model | XGBoost 2.x, scikit-learn (StandardScaler, train/test split) |
| Explainability | SHAP (TreeExplainer) |
| Data | NumPy, Pandas (synthetic LendingClub-style) |
| Frontend | React 18, Vite 4, vanilla CSS |
| Fonts | Inter, JetBrains Mono (Google Fonts) |

---

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&height=100&color=gradient&customColorList=6,8,12,14,20&section=footer" width="100%" alt="footer" />

</div>

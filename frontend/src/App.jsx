import { useState } from "react";
import "./App.css";

const GRADE_COLORS = {
  A: { bg: "#166534", text: "#bbf7d0", label: "Excellent" },
  B: { bg: "#365314", text: "#d9f99d", label: "Good" },
  C: { bg: "#713f12", text: "#fef08a", label: "Fair" },
  D: { bg: "#7c2d12", text: "#fed7aa", label: "Below Average" },
  E: { bg: "#7f1d1d", text: "#fecaca", label: "Poor" },
  F: { bg: "#450a0a", text: "#fca5a5", label: "Very Poor" },
};

const FEATURE_LABELS = {
  loan_amount: "Loan Amount",
  annual_income: "Annual Income",
  dti: "Debt-to-Income Ratio",
  credit_score: "Credit Score",
  employment_years: "Employment Years",
  home_ownership: "Home Ownership",
  purpose: "Loan Purpose",
  interest_rate: "Interest Rate",
  delinquencies: "Delinquencies",
  open_accounts: "Open Accounts",
};

const defaultForm = {
  loan_amount: "15000",
  annual_income: "65000",
  dti: "18",
  credit_score: "700",
  employment_years: "5",
  home_ownership: "RENT",
  purpose: "debt_consolidation",
  interest_rate: "12",
  delinquencies: "0",
  open_accounts: "8",
};

function GaugeArc({ score }) {
  const radius = 80;
  const cx = 110;
  const cy = 110;
  const startAngle = Math.PI;
  const endAngle = 0;
  const frac = score / 100;
  const sweepAngle = Math.PI * frac;
  const angle = startAngle - sweepAngle;
  const x = cx + radius * Math.cos(angle);
  const y = cy - radius * Math.sin(angle);
  const bgPath = `M ${cx - radius} ${cy} A ${radius} ${radius} 0 0 1 ${cx + radius} ${cy}`;
  const fgPath =
    frac > 0
      ? `M ${cx - radius} ${cy} A ${radius} ${radius} 0 ${frac > 0.5 ? 1 : 0} 1 ${x} ${y}`
      : "";

  const color =
    score < 20
      ? "#22c55e"
      : score < 40
      ? "#84cc16"
      : score < 60
      ? "#eab308"
      : score < 75
      ? "#f97316"
      : "#ef4444";

  return (
    <svg viewBox="0 0 220 130" className="gauge-svg">
      <path d={bgPath} fill="none" stroke="#2d2d3a" strokeWidth="18" strokeLinecap="round" />
      {fgPath && (
        <path
          d={fgPath}
          fill="none"
          stroke={color}
          strokeWidth="18"
          strokeLinecap="round"
          className="gauge-arc"
        />
      )}
      <text x={cx} y={cy - 10} textAnchor="middle" className="gauge-score" fill={color}>
        {score.toFixed(1)}%
      </text>
      <text x={cx} y={cy + 14} textAnchor="middle" className="gauge-label" fill="#9ca3af">
        Default Risk
      </text>
      <text x={cx - radius + 4} y={cy + 22} textAnchor="middle" className="gauge-tick" fill="#6b7280">
        0
      </text>
      <text x={cx + radius - 4} y={cy + 22} textAnchor="middle" className="gauge-tick" fill="#6b7280">
        100
      </text>
    </svg>
  );
}

function ShapBar({ feature, value, raw }) {
  const label = FEATURE_LABELS[feature] || feature;
  const isPositive = value > 0;
  const maxBar = 120;
  const barWidth = Math.min(Math.abs(value) * 400, maxBar);

  return (
    <div className="shap-row">
      <span className="shap-feature">{label}</span>
      <div className="shap-bar-wrap">
        <div
          className="shap-bar"
          style={{
            width: `${barWidth}px`,
            background: isPositive
              ? "linear-gradient(90deg,#dc2626,#ef4444)"
              : "linear-gradient(90deg,#16a34a,#22c55e)",
            marginLeft: isPositive ? "50%" : `calc(50% - ${barWidth}px)`,
          }}
        />
        <div className="shap-center-line" />
      </div>
      <span className={`shap-val ${isPositive ? "pos" : "neg"}`}>
        {isPositive ? "+" : ""}
        {value.toFixed(3)}
      </span>
    </div>
  );
}

export default function App() {
  const [form, setForm] = useState(defaultForm);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const handleChange = (e) => {
    setForm({ ...form, [e.target.name]: e.target.value });
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setLoading(true);
    setError(null);
    setResult(null);

    try {
      const payload = {
        loan_amount: parseFloat(form.loan_amount),
        annual_income: parseFloat(form.annual_income),
        dti: parseFloat(form.dti),
        credit_score: parseFloat(form.credit_score),
        employment_years: parseFloat(form.employment_years),
        home_ownership: form.home_ownership,
        purpose: form.purpose,
        interest_rate: parseFloat(form.interest_rate),
        delinquencies: parseInt(form.delinquencies),
        open_accounts: parseInt(form.open_accounts),
      };

      const res = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.error || "Prediction failed");
      }

      const data = await res.json();
      setResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const gradeInfo = result ? GRADE_COLORS[result.grade] || GRADE_COLORS.F : null;

  return (
    <div className="app">
      <header className="header">
        <div className="header-inner">
          <div className="logo">
            <span className="logo-icon">⬡</span>
            <span className="logo-text">LoanRisk<span className="logo-accent">AI</span></span>
          </div>
          <p className="header-sub">XGBoost · SHAP Explainability · Credit Grade A–F</p>
        </div>
      </header>

      <main className="main">
        <div className="grid">
          {/* Form Panel */}
          <section className="card form-card">
            <h2 className="card-title">Loan Application</h2>
            <form onSubmit={handleSubmit} className="form">
              <div className="form-grid">
                <div className="field">
                  <label>Loan Amount ($)</label>
                  <input
                    type="number"
                    name="loan_amount"
                    value={form.loan_amount}
                    onChange={handleChange}
                    min="1000"
                    max="50000"
                    required
                  />
                </div>
                <div className="field">
                  <label>Annual Income ($)</label>
                  <input
                    type="number"
                    name="annual_income"
                    value={form.annual_income}
                    onChange={handleChange}
                    min="20000"
                    required
                  />
                </div>
                <div className="field">
                  <label>Debt-to-Income Ratio (%)</label>
                  <input
                    type="number"
                    name="dti"
                    value={form.dti}
                    onChange={handleChange}
                    min="0"
                    max="50"
                    step="0.1"
                    required
                  />
                </div>
                <div className="field">
                  <label>Credit Score</label>
                  <input
                    type="number"
                    name="credit_score"
                    value={form.credit_score}
                    onChange={handleChange}
                    min="580"
                    max="850"
                    required
                  />
                </div>
                <div className="field">
                  <label>Employment Years</label>
                  <input
                    type="number"
                    name="employment_years"
                    value={form.employment_years}
                    onChange={handleChange}
                    min="0"
                    max="30"
                    step="0.5"
                    required
                  />
                </div>
                <div className="field">
                  <label>Interest Rate (%)</label>
                  <input
                    type="number"
                    name="interest_rate"
                    value={form.interest_rate}
                    onChange={handleChange}
                    min="5"
                    max="30"
                    step="0.1"
                    required
                  />
                </div>
                <div className="field">
                  <label>Delinquencies (past 2yr)</label>
                  <input
                    type="number"
                    name="delinquencies"
                    value={form.delinquencies}
                    onChange={handleChange}
                    min="0"
                    max="5"
                    required
                  />
                </div>
                <div className="field">
                  <label>Open Accounts</label>
                  <input
                    type="number"
                    name="open_accounts"
                    value={form.open_accounts}
                    onChange={handleChange}
                    min="2"
                    max="20"
                    required
                  />
                </div>
                <div className="field">
                  <label>Home Ownership</label>
                  <select name="home_ownership" value={form.home_ownership} onChange={handleChange}>
                    <option value="RENT">Rent</option>
                    <option value="OWN">Own</option>
                    <option value="MORTGAGE">Mortgage</option>
                  </select>
                </div>
                <div className="field">
                  <label>Loan Purpose</label>
                  <select name="purpose" value={form.purpose} onChange={handleChange}>
                    <option value="debt_consolidation">Debt Consolidation</option>
                    <option value="credit_card">Credit Card</option>
                    <option value="home_improvement">Home Improvement</option>
                    <option value="other">Other</option>
                  </select>
                </div>
              </div>

              <button type="submit" className="submit-btn" disabled={loading}>
                {loading ? (
                  <span className="spinner-wrap">
                    <span className="spinner" /> Analyzing...
                  </span>
                ) : (
                  "Assess Default Risk"
                )}
              </button>
            </form>

            {error && (
              <div className="error-box">
                <span>Error: {error}</span>
              </div>
            )}
          </section>

          {/* Results Panel */}
          <section className="card result-card">
            <h2 className="card-title">Risk Assessment</h2>

            {!result && !loading && (
              <div className="placeholder">
                <div className="placeholder-icon">⬡</div>
                <p>Submit the form to see the risk analysis</p>
              </div>
            )}

            {loading && (
              <div className="placeholder">
                <div className="big-spinner" />
                <p>Running XGBoost inference...</p>
              </div>
            )}

            {result && (
              <div className="result-body">
                {/* Gauge */}
                <div className="gauge-wrap">
                  <GaugeArc score={result.risk_score} />
                </div>

                {/* Grade Badge */}
                <div className="grade-section">
                  <div
                    className="grade-badge"
                    style={{ background: gradeInfo.bg, color: gradeInfo.text }}
                  >
                    <span className="grade-letter">{result.grade}</span>
                    <span className="grade-desc">{gradeInfo.label}</span>
                  </div>
                  <div className="prob-tag">
                    Default Probability: <strong>{(result.default_probability * 100).toFixed(2)}%</strong>
                  </div>
                </div>

                {/* Recommendation */}
                <div className="recommendation">
                  <div className="rec-label">Recommendation</div>
                  <p>{result.recommendation}</p>
                </div>

                {/* SHAP Chart */}
                <div className="shap-section">
                  <div className="shap-title">
                    SHAP Feature Impact
                    <span className="shap-legend">
                      <span className="dot red" /> Increases risk
                      <span className="dot green" /> Reduces risk
                    </span>
                  </div>
                  <div className="shap-chart">
                    {result.shap_values.map((sv) => (
                      <ShapBar key={sv.feature} {...sv} />
                    ))}
                  </div>
                </div>
              </div>
            )}
          </section>
        </div>
      </main>

      <footer className="footer">
        <p>Loan Default Risk Scorer &mdash; XGBoost + SHAP Explainability</p>
      </footer>
    </div>
  );
}

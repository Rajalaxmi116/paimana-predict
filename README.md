# PAIMANA Predict (Challenge CH-33)
Predictive Cost & Time Overrun Analytics for Infrastructure Portfolios. 100% open source (Python, pandas,
scikit-learn, LightGBM, SHAP, Streamlit, optional Ollama LLM).

## Run (Windows / Mac / Linux)
```bash
python -m venv venv
venv\Scripts\activate          # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
python generate_data.py        # 1) creates data/projects.csv  (synthetic, 1,981 projects)
python train_models.py         # 2) trains models, SHAP, risk scores, alerts -> models/ + outputs/
streamlit run app.py           # 3) opens the dashboard at http://localhost:8501
```

## Files
| File | Purpose |
|---|---|
| generate_data.py | Synthetic portfolio shaped like PAIMANA (swap with real export) |
| common.py | Schema, feature engineering (CUF gap, progress gap, schedule slip), risk-score formula |
| train_models.py | Ridge/mean baselines vs LightGBM, CUF ablation, SHAP, risk score, alerts |
| app.py | Dashboard: benchmarking, risk register/alerts, drivers + CUF analysis, what-if, assistant |
| assistant.py | Natural-language portfolio query assistant (+ optional Ollama LLM narrative) |

## Using real PAIMANA data
Replace `data/projects.csv` with a file having the same columns (see generate_data.py), then re-run step 2.

## Optional: LLM assistant
Install Ollama, `ollama pull llama3.2`, then tick "Use local LLM" in the Assistant tab.
Example questions: `top 10 risky projects in Railways`, `compare sectors`, `how many high risk projects in Bihar`,
`show alerts for Power`, `explain PRJ-0042`.

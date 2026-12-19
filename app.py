import json
import joblib
import pandas as pd
import shap
import streamlit as st

from assistant import answer
from common import CAT, build_features, feature_group, risk_from_predictions

st.set_page_config(page_title="PAIMANA Predict", layout="wide")
st.title("PAIMANA Predict - Cost & Time Overrun Analytics")

try:
    df = pd.read_csv("outputs/portfolio_scored.csv")
    metrics = json.load(open("outputs/metrics.json"))
except FileNotFoundError:
    st.error("Run `python generate_data.py` and `python train_models.py` first.")
    st.stop()

# ---------- sidebar filters ----------
st.sidebar.header("Filters")
f = df
for col in ["ministry", "sector", "state", "agency"]:
    sel = st.sidebar.multiselect(col.title(), sorted(df[col].unique()))
    if sel:
        f = f[f[col].isin(sel)]
st.sidebar.caption(f"{len(f)} of {len(df)} projects selected")

tabs = st.tabs(["Benchmarking", "Risk register & alerts", "Models & drivers", "What-if predictor", "Assistant"])

# ---------- 1. benchmarking ----------
with tabs[0]:
    c = st.columns(5)
    c[0].metric("Projects", len(f))
    c[1].metric("Sanctioned cost (Rs lakh cr)", f"{f.sanctioned_cost_cr.sum() / 1e5:.2f}")
    c[2].metric("Avg cost overrun (actual)", f"{f.cost_overrun_pct.mean():.1f}%")
    c[3].metric("Avg time overrun (actual)", f"{f.time_overrun_pct.mean():.1f}%")
    c[4].metric("High-risk projects", int((f.risk_band == "High").sum()))
    dim = st.radio("Compare by", ["ministry", "sector", "state", "agency"], horizontal=True)
    g = f.groupby(dim).agg(projects=("project_id", "count"), avg_cost_overrun=("cost_overrun_pct", "mean"),
                           avg_time_overrun=("time_overrun_pct", "mean"), avg_pred_cost=("pred_cost_overrun_pct", "mean"),
                           avg_risk=("risk_score", "mean"), high_risk=("risk_band", lambda s: (s == "High").sum())).round(1)
    g = g.sort_values("avg_risk", ascending=False)
    a, b = st.columns(2)
    a.subheader("Average cost overrun %"); a.bar_chart(g["avg_cost_overrun"])
    b.subheader("Average time overrun %"); b.bar_chart(g["avg_time_overrun"])
    st.dataframe(g)

# ---------- 2. risk register ----------
with tabs[1]:
    st.subheader("Early-warning alerts")
    al = f[f.alert].sort_values("risk_score", ascending=False)
    st.write(f"**{len(al)}** projects flagged: high predicted overrun and under 85% physical progress.")
    st.dataframe(al[["project_id", "project_name", "ministry", "state", "risk_score",
                     "pred_cost_overrun_pct", "pred_time_overrun_pct", "alert_reason"]])
    st.subheader("Risk register")
    st.dataframe(f.sort_values("risk_score", ascending=False)[
        ["project_id", "project_name", "sector", "agency", "sanctioned_cost_cr", "risk_score", "risk_band",
         "pred_cost_overrun_pct", "pred_time_overrun_pct", "cost_top_drivers"]])

# ---------- 3. models & drivers ----------
with tabs[2]:
    st.subheader("Model performance vs classical baselines (hold-out 20%)")
    for k, label in [("cost", "Cost overrun"), ("time", "Time overrun")]:
        st.markdown(f"**{label}**  -  ML lift vs Ridge (MAE): `{metrics[k]['ml_lift_vs_ridge_mae_pct']}%`, "
                    f"CUF features change MAE by `{metrics[k]['cuf_contribution_mae_pct']}%`")
        st.dataframe(pd.DataFrame(metrics[k]["models"]).T)
    st.subheader("Cost-escalation drivers (SHAP, mean |impact| in % points)")
    k = st.radio("Target", ["cost", "time"], horizontal=True)
    gl = pd.read_csv(f"outputs/shap_global_{k}.csv", index_col=0).iloc[:, 0]
    st.bar_chart(gl)
    st.subheader("CUF gap analysis")
    d = df.copy()
    d["cuf_gap_bucket"] = pd.cut(d.cuf_actual - d.cuf_planned, [-100, -20, -10, -5, 0, 100],
                                 labels=["<-20", "-20..-10", "-10..-5", "-5..0", ">0"])
    st.write("Average overrun by CUF gap (actual - planned). Negative gap = under-performance.")
    st.bar_chart(d.groupby("cuf_gap_bucket", observed=True)[["cost_overrun_pct", "time_overrun_pct"]].mean())
    mv = metrics["missing_variable_insight"]
    st.info(f"CUF (actual) is missing for {mv['cuf_actual_missing_pct']}% of projects. Avg cost overrun when missing: "
            f"{mv['avg_cost_overrun_when_cuf_missing']}% vs {mv['avg_cost_overrun_when_cuf_present']}% when reported. "
            f"Land-acquisition % is missing for {mv['land_acquired_missing_pct']}%.")

# ---------- 4. what-if ----------
with tabs[3]:
    st.subheader("Predict overruns for a new / hypothetical project")
    cm, ct = joblib.load("models/cost_model.joblib"), joblib.load("models/time_model.joblib")
    c1, c2, c3 = st.columns(3)
    ministry = c1.selectbox("Ministry", sorted(df.ministry.unique()))
    ref = df[df.ministry == ministry]
    sector = ref.sector.iloc[0]
    agency = c1.selectbox("Agency", sorted(ref.agency.unique()))
    state = c1.selectbox("State", sorted(df.state.unique()))
    contract = c1.selectbox("Contract type", sorted(df.contract_type.unique()))
    cost = c2.number_input("Sanctioned cost (Rs cr)", 150.0, 100000.0, 1500.0)
    dur = c2.number_input("Planned duration (months)", 6, 180, 48)
    elapsed = c2.number_input("Months elapsed", 1, 240, 24)
    pk = c2.number_input("No. of packages", 1, 50, 6)
    land = c3.slider("Land acquired %", 0, 100, 70)
    clr = c3.slider("Clearance delay (months)", 0.0, 48.0, 6.0)
    phys = c3.slider("Physical progress %", 0, 100, 40)
    fin = c3.slider("Financial progress %", 0, 100, 45)
    cp = c3.slider("CUF planned", 40, 100, 80)
    ca = c3.slider("CUF actual", 20, 100, 72)
    row = pd.DataFrame([dict(ministry=ministry, sector=sector, state=state, agency=agency, contract_type=contract,
                             sanctioned_cost_cr=cost, planned_duration_months=dur, start_year=2024 - elapsed // 12,
                             months_elapsed=elapsed, land_acquired_pct=land, clearance_delay_months=clr,
                             num_packages=pk, physical_progress_pct=phys, financial_progress_pct=fin,
                             cuf_planned=cp, cuf_actual=ca)])
    pc = float(cm["model"].predict(build_features(row, cm["columns"]))[0])
    pt = float(ct["model"].predict(build_features(row, ct["columns"]))[0])
    sc, bd = risk_from_predictions([pc], [pt])
    m = st.columns(3)
    m[0].metric("Predicted cost overrun", f"{pc:.1f}%")
    m[1].metric("Predicted time overrun", f"{pt:.1f}%")
    m[2].metric("Risk score", f"{sc[0]:.0f} ({bd[0]})")
    X = build_features(row, cm["columns"])
    sv = shap.TreeExplainer(cm["model"]).shap_values(X)[0]
    imp = pd.Series(sv, index=X.columns).groupby(feature_group).sum().sort_values()
    st.write("Why (SHAP contribution to cost overrun, % points)")
    st.bar_chart(imp)

# ---------- 5. assistant ----------
with tabs[4]:
    st.subheader("Project Intelligence Assistant")
    st.caption("Ask in plain English. If Ollama is running locally, an open-source LLM adds a narrative summary.")
    use_llm = st.toggle("Use local LLM (Ollama)", value=False)
    q = st.text_input("Question", placeholder="top 10 risky projects in Railways")
    if q:
        txt, tbl = answer(q, df, use_llm)
        st.write(txt)
        if tbl is not None:
            st.dataframe(tbl)

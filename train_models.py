"""Trains cost & time overrun models, compares them to statistical baselines, runs the CUF ablation,
computes SHAP drivers, risk scores and early-warning alerts."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMRegressor
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import CUF_FEATS, TARGETS, build_features, feature_group, risk_from_predictions

Path("models").mkdir(exist_ok=True)
Path("outputs").mkdir(exist_ok=True)
df = pd.read_csv("data/projects.csv")


def lgbm():
    return LGBMRegressor(n_estimators=700, learning_rate=0.02, num_leaves=6, min_child_samples=30, reg_lambda=5.0,
                         subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=42, verbose=-1)


def ridge():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=5.0))


def metrics(y, p):
    return {"MAE": round(mean_absolute_error(y, p), 3),
            "RMSE": round(float(np.sqrt(mean_squared_error(y, p))), 3),
            "R2": round(r2_score(y, p), 3)}


X_all = build_features(df)
cols = list(X_all.columns)
report, scored, shap_frames = {}, df.copy(), {}

for key, target in TARGETS.items():
    y = df[target]
    idx_tr, idx_te = train_test_split(np.arange(len(df)), test_size=0.2, random_state=42)
    Xtr, Xte, ytr, yte = X_all.iloc[idx_tr], X_all.iloc[idx_te], y.iloc[idx_tr], y.iloc[idx_te]

    res = {}
    res["Naive mean (baseline)"] = metrics(yte, DummyRegressor().fit(Xtr, ytr).predict(Xte))
    res["Ridge regression (classical baseline)"] = metrics(yte, ridge().fit(Xtr, ytr).predict(Xte))
    res["LightGBM (proposed)"] = metrics(yte, lgbm().fit(Xtr, ytr).predict(Xte))
    nocuf = [c for c in cols if c not in CUF_FEATS]
    res["LightGBM without CUF features (ablation)"] = metrics(
        yte, lgbm().fit(Xtr[nocuf], ytr).predict(Xte[nocuf]))
    base, best = res["Ridge regression (classical baseline)"]["MAE"], res["LightGBM (proposed)"]["MAE"]
    noc = res["LightGBM without CUF features (ablation)"]["MAE"]
    report[key] = {"models": res,
                   "ml_lift_vs_ridge_mae_pct": round((base - best) / base * 100, 1),
                   "cuf_contribution_mae_pct": round((noc - best) / noc * 100, 1)}

    # out-of-fold predictions for the whole portfolio (no in-sample optimism)
    oof = cross_val_predict(lgbm(), X_all, y, cv=KFold(5, shuffle=True, random_state=42))
    scored[f"pred_{key}_overrun_pct"] = oof.round(2)

    # final model on all data + SHAP
    final = lgbm().fit(X_all, y)
    joblib.dump({"model": final, "columns": cols}, f"models/{key}_model.joblib")
    sv = shap.TreeExplainer(final).shap_values(X_all)
    groups = {}
    for j, c in enumerate(cols):
        groups.setdefault(feature_group(c), []).append(j)
    sg = pd.DataFrame({g: sv[:, js].sum(axis=1) for g, js in groups.items()})
    sg.insert(0, "project_id", df["project_id"].values)
    sg.to_csv(f"outputs/shap_{key}.csv", index=False)
    shap_frames[key] = sg.drop(columns="project_id")
    glob = sg.drop(columns="project_id").abs().mean().sort_values(ascending=False)
    glob.rename("mean_abs_shap").to_csv(f"outputs/shap_global_{key}.csv")

    def top3(row):
        s = row.reindex(row.abs().sort_values(ascending=False).index)[:3]
        return "; ".join(f"{k} ({v:+.1f})" for k, v in s.items())
    scored[f"{key}_top_drivers"] = shap_frames[key].apply(top3, axis=1)

# risk score, bands and early-warning alerts
score, band = risk_from_predictions(scored["pred_cost_overrun_pct"], scored["pred_time_overrun_pct"])
scored["risk_score"], scored["risk_band"] = score.round(1), band
scored["alert"] = (scored["risk_band"] == "High") & (scored["physical_progress_pct"] < 85)
scored["alert_reason"] = np.where(scored["alert"],
                                  "High predicted overrun; main drivers: " + scored["cost_top_drivers"], "")
scored.to_csv("outputs/portfolio_scored.csv", index=False)

# missing-variable insight
miss = df["cuf_actual"].isna()
report["missing_variable_insight"] = {
    "cuf_actual_missing_pct": round(miss.mean() * 100, 1),
    "avg_cost_overrun_when_cuf_missing": round(df.loc[miss, "cost_overrun_pct"].mean(), 2),
    "avg_cost_overrun_when_cuf_present": round(df.loc[~miss, "cost_overrun_pct"].mean(), 2),
    "land_acquired_missing_pct": round(df["land_acquired_pct"].isna().mean() * 100, 1),
}
json.dump(report, open("outputs/metrics.json", "w"), indent=2)

for k in TARGETS:
    print(f"\n=== {k.upper()} overrun ===")
    for m, v in report[k]["models"].items():
        print(f"{m:45s} MAE={v['MAE']:7.3f}  RMSE={v['RMSE']:7.3f}  R2={v['R2']:.3f}")
    print(f"ML lift vs Ridge (MAE): {report[k]['ml_lift_vs_ridge_mae_pct']}%   |  CUF adds: {report[k]['cuf_contribution_mae_pct']}%")
print("\nRisk bands:\n", scored["risk_band"].value_counts().to_string())
print("Alerts:", int(scored["alert"].sum()))

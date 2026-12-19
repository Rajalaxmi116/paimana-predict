"""Project Intelligence Assistant: answers natural-language portfolio queries.
Data work is done with pandas (reliable). If a local open-source LLM is running in Ollama,
it additionally writes a short narrative from the computed table (100% open-source, offline)."""
import json
import os
import re
import urllib.request

import pandas as pd

DIMS = ["ministry", "sector", "state", "agency"]
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")


def _filters(q, df):
    ql, f = q.lower(), {}
    for d in DIMS:
        hits = [v for v in df[d].unique() if v.lower() in ql]
        if hits:
            f[d] = max(hits, key=len)
    return f


def _apply(df, f):
    for k, v in f.items():
        df = df[df[k] == v]
    return df


def _group(df, dim):
    g = df.groupby(dim).agg(projects=("project_id", "count"),
                            avg_cost_overrun=("cost_overrun_pct", "mean"),
                            avg_time_overrun=("time_overrun_pct", "mean"),
                            avg_pred_cost=("pred_cost_overrun_pct", "mean"),
                            avg_risk=("risk_score", "mean"),
                            high_risk=("risk_band", lambda s: (s == "High").sum()))
    return g.round(1).sort_values("avg_risk", ascending=False).reset_index()


def _llm_narrative(question, table):
    try:
        prompt = ("You are a portfolio analyst for Indian infrastructure projects. Using ONLY this table, "
                  f"answer in 3 short sentences.\nQuestion: {question}\nTable:\n{table.head(12).to_csv(index=False)}")
        req = urllib.request.Request(OLLAMA_URL, json.dumps(
            {"model": OLLAMA_MODEL, "prompt": prompt, "stream": False}).encode(),
            {"Content-Type": "application/json"})
        return json.loads(urllib.request.urlopen(req, timeout=60).read())["response"].strip()
    except Exception:
        return None


def answer(query: str, df: pd.DataFrame, use_llm: bool = True):
    q = query.lower()
    f = _filters(query, df)
    sub = _apply(df, f)
    scope = ", ".join(f"{k}={v}" for k, v in f.items()) or "the whole portfolio"
    n = int(m.group(1)) if (m := re.search(r"\b(?:top|first|worst)\s+(\d+)", q)) else 10
    cols = ["project_id", "project_name", "ministry", "state", "sanctioned_cost_cr",
            "pred_cost_overrun_pct", "pred_time_overrun_pct", "risk_score", "risk_band"]

    if m := re.search(r"prj-\d{4}", q):                                  # explain one project
        pid = m.group(0).upper()
        row = df[df.project_id == pid]
        if row.empty:
            return f"No project with id {pid}.", None
        r = row.iloc[0]
        txt = (f"{pid} ({r.project_name}): predicted cost overrun {r.pred_cost_overrun_pct:.1f}%, "
               f"time overrun {r.pred_time_overrun_pct:.1f}%, risk {r.risk_score:.0f} ({r.risk_band}). "
               f"Cost drivers: {r.cost_top_drivers}. Time drivers: {r.time_top_drivers}.")
        return txt, row[cols]
    if "alert" in q or "early warning" in q or "early-warning" in q:
        t = sub[sub.alert].sort_values("risk_score", ascending=False)[cols + ["alert_reason"]].head(n)
        txt = f"{int(sub.alert.sum())} early-warning alerts in {scope}. Showing the top {len(t)}."
    elif re.search(r"\bhow many\b|\bcount\b", q):
        band = next((b for b in ["high", "medium", "low"] if b in q), None)
        s = sub[sub.risk_band == band.capitalize()] if band else sub
        return f"{len(s)} projects" + (f" with {band} risk" if band else "") + f" in {scope}.", None
    elif re.search(r"compare|average|avg|mean|benchmark|by (ministry|sector|state|agency)|which (ministry|sector|state|agency)", q):
        dim = next((d for d in DIMS if re.search(rf"\b{d}\b|\b{d[:-1]}ies\b|\b{d}s\b", q)), "sector")
        t = _group(sub, dim)
        txt = f"Benchmark by {dim} for {scope} (sorted by average predicted risk)."
    elif re.search(r"risk|worst|top|overrun|delay", q):
        t = sub.sort_values("risk_score", ascending=False)[cols].head(n)
        txt = f"Top {len(t)} highest-risk projects in {scope}."
    else:
        return ("Try: 'top 10 risky projects in Railways', 'compare sectors', 'how many high risk projects in Bihar', "
                "'show alerts for Power', 'explain PRJ-0042'."), None
    if use_llm and (nar := _llm_narrative(query, t)):
        txt += "\n\n" + nar
    return txt, t

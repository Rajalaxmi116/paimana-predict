"""Generates a SYNTHETIC portfolio shaped like the MoSPI PAIMANA data (~1,981 projects).
Replace data/projects.csv with a real export (same columns) to train on real data."""
import numpy as np
import pandas as pd
from pathlib import Path

rng = np.random.default_rng(42)
N = 1981

MINISTRIES = {  # ministry: (sector, [agencies], weight, base cost ov, base time ov)
    "Railways": ("Railways", ["IRCON", "RVNL", "DFCCIL", "Zonal Railway"], 0.27, 14, 25),
    "Road Transport & Highways": ("Roads", ["NHAI", "NHIDCL", "MoRTH-PWD"], 0.25, 9, 18),
    "Power": ("Power", ["NTPC", "PGCIL", "NHPC", "SJVN"], 0.14, 17, 30),
    "Petroleum & Natural Gas": ("Petroleum", ["IOCL", "GAIL", "ONGC"], 0.08, 7, 14),
    "Coal": ("Coal", ["Coal India", "NLC India"], 0.05, 10, 20),
    "Civil Aviation": ("Airports", ["AAI"], 0.04, 12, 22),
    "Ports, Shipping & Waterways": ("Ports", ["Sagarmala-SCI", "Deendayal Port", "VOC Port"], 0.06, 11, 21),
    "Housing & Urban Affairs": ("Urban Transit", ["DMRC", "MMRDA", "CMRL"], 0.07, 20, 34),
    "Jal Shakti": ("Water", ["NWDA", "CWC", "NMCG"], 0.04, 15, 28),
}
STATES = ["Uttar Pradesh", "Maharashtra", "Gujarat", "Rajasthan", "Madhya Pradesh", "Odisha",
          "Andhra Pradesh", "Telangana", "Karnataka", "Tamil Nadu", "Kerala", "West Bengal",
          "Bihar", "Jharkhand", "Assam", "Delhi", "Haryana", "Punjab", "Chhattisgarh", "Uttarakhand"]
STATE_EFFECT = {s: rng.normal(0, 3) for s in STATES}
AGENCY_EFFECT = {a: rng.normal(0, 3) for m in MINISTRIES.values() for a in m[1]}

names = list(MINISTRIES)
w = np.array([MINISTRIES[m][2] for m in names]); w /= w.sum()
ministry = rng.choice(names, N, p=w)
sector = np.array([MINISTRIES[m][0] for m in ministry])
agency = np.array([rng.choice(MINISTRIES[m][1]) for m in ministry])
state = rng.choice(STATES, N)
base_c = np.array([MINISTRIES[m][3] for m in ministry])
base_t = np.array([MINISTRIES[m][4] for m in ministry])

cost = np.clip(rng.lognormal(np.log(1450), 0.9, N), 150, 60000)
duration = np.clip(rng.normal(44, 14, N) + 4 * np.log(cost / 150), 12, 120).round()
start_year = rng.integers(2008, 2025, N)
max_elapsed = (2026 - start_year) * 12
months_elapsed = np.clip(rng.uniform(0.25, 1.0, N) * max_elapsed, 6, None).round()
land = np.where(np.isin(sector, ["Railways", "Roads", "Urban Transit"]),
                rng.beta(4, 2.2, N), rng.beta(6, 1.8, N)) * 100
land[rng.random(N) < 0.12] = np.nan                       # missing variable
clr_raw = rng.exponential(5, N) * np.where(np.isin(sector, ["Power", "Urban Transit", "Railways"]), 1.4, 1.0)
clearance_delay = np.where(rng.random(N) < 0.35, 0, clr_raw).round(1)
packages = rng.poisson(6, N) + 1
contract = rng.choice(["EPC", "Item-rate", "BOT/PPP", "Cost-plus"], N, p=[.45, .3, .15, .1])

elapsed_pct = months_elapsed / duration * 100
physical = np.clip(elapsed_pct * rng.uniform(0.55, 1.05, N) - clearance_delay * 0.6, 2, 100).round(1)
financial = np.clip(physical + rng.normal(3, 8, N), 1, 100).round(1)
cuf_planned = rng.uniform(60, 95, N).round(1)
cuf_actual = np.clip(cuf_planned - np.abs(rng.normal(4 + 0.25 * clearance_delay, 8, N)) + rng.normal(1, 2, N), 20, 100).round(1)
cuf_actual[rng.random(N) < 0.30] = np.nan                  # missing variable

cuf_gap = cuf_actual - cuf_planned
land_f = np.nan_to_num(land, nan=75)
cuf_f = np.nan_to_num(cuf_gap, nan=-5)
slip = elapsed_pct - physical
prog_gap = financial - physical

st_eff = np.array([STATE_EFFECT[s_] for s_ in state])
ag_eff = np.array([AGENCY_EFFECT[a_] for a_ in agency])
hard = (clearance_delay > 12) & (land_f < 60)                       # compound-risk interaction
# non-linear, interaction-heavy generating process (typical of real overrun data)
cost_ov = (base_c * (1 + clearance_delay / 14) * (1 + (100 - land_f) / 120)
           + 0.02 * np.maximum(0, -cuf_f) ** 2 + 0.6 * np.maximum(0, prog_gap - 5)
           + 2.5 * np.log(cost / 150) * (sector == "Urban Transit") + 1.2 * np.log(cost / 150)
           - np.where(contract == "BOT/PPP", 4, 0) + np.where(contract == "Cost-plus", 3, 0)
           + np.where(hard, 10, 0) + np.where((packages > 9) & (contract == "EPC"), 5, 0)
           + st_eff + ag_eff + rng.standard_t(4, N) * 4.5 - 14)
time_ov = (0.6 * base_t * (1 + clearance_delay / 20) * (1 + (100 - land_f) / 200)
           + 0.006 * np.maximum(0, slip - 10) ** 2 + 0.015 * np.maximum(0, -cuf_f) ** 2
           + 0.7 * packages + np.where(hard, 18, 0) + 0.5 * st_eff + 0.5 * ag_eff
           + 0.3 * (cost_ov - cost_ov.mean()) + rng.standard_t(4, N) * 16 - 12)

df = pd.DataFrame({
    "project_id": [f"PRJ-{i:04d}" for i in range(1, N + 1)],
    "project_name": [f"{s} project #{i} ({st})" for i, (s, st) in enumerate(zip(sector, state), 1)],
    "ministry": ministry, "sector": sector, "state": state, "agency": agency, "contract_type": contract,
    "sanctioned_cost_cr": cost.round(1), "planned_duration_months": duration, "start_year": start_year,
    "months_elapsed": months_elapsed, "land_acquired_pct": np.round(land, 1),
    "clearance_delay_months": clearance_delay, "num_packages": packages,
    "physical_progress_pct": physical, "financial_progress_pct": financial,
    "cuf_planned": cuf_planned, "cuf_actual": cuf_actual,
    "cost_overrun_pct": np.clip(cost_ov, -10, 150).round(2),
    "time_overrun_pct": np.clip(time_ov, -5, 300).round(2),
})
Path("data").mkdir(exist_ok=True)
df.to_csv("data/projects.csv", index=False)
print(f"Wrote data/projects.csv  ({len(df)} projects, ~Rs {cost.sum()/1e5:.1f} lakh crore)")

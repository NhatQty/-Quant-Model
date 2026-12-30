
from __future__ import annotations
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd

def prior_zscore(values: pd.Series, min_history: int = 5) -> pd.Series:
    """Z-score event t against prior events only; avoids look-ahead."""
    prior = values.shift(1)
    mu = prior.expanding(min_periods=min_history).mean()
    sd = prior.expanding(min_periods=min_history).std(ddof=1)
    return (values - mu) / sd.replace(0, np.nan)

def event_reaction(df: pd.DataFrame) -> pd.DataFrame:
    required = {"release_time", "market_time", "market_close"}
    if not required.issubset(df.columns):
        return pd.DataFrame()
    x = df.copy()
    x["release_time"] = pd.to_datetime(x["release_time"], utc=True, errors="coerce")
    x["market_time"] = pd.to_datetime(x["market_time"], utc=True, errors="coerce")
    x["market_close"] = pd.to_numeric(x["market_close"], errors="coerce")
    x = x.dropna(subset=["release_time", "market_time", "market_close"])
    rows = []
    for release, g in x.groupby("release_time"):
        g = g.sort_values("market_time").drop_duplicates("market_time")
        g["ret_pct"] = np.log(g.market_close / g.market_close.shift(1)) * 100
        g["mins"] = (g.market_time - release).dt.total_seconds() / 60
        row = {"release_time": release}
        for m in (5, 15, 30, 60, 120):
            w = g[(g.mins >= 0) & (g.mins <= m)]
            row[f"CAR_0_{m}m_pct"] = w.ret_pct.sum() if len(w) else np.nan
        pre = g[(g.mins >= -60) & (g.mins < 0)].ret_pct
        post = g[(g.mins >= 0) & (g.mins <= 60)].ret_pct
        row["pre_volatility"] = pre.std(ddof=1)
        row["post_volatility"] = post.std(ddof=1)
        rows.append(row)
    return pd.DataFrame(rows)

def save_outputs(events, reaction, outdir, prefix):
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    events.to_csv(outdir / f"{prefix}_analysis.csv", index=False)
    if not reaction.empty:
        reaction.to_csv(outdir / f"{prefix}_market_reaction.csv", index=False)
    summary = {
        "module": prefix,
        "rows": int(len(events)),
        "method": "Historical expanding statistics use prior observations only.",
        "warning": "Statistical description, not a guaranteed market-direction forecast.",
        "records": events.replace({np.nan: None}).to_dict("records"),
    }
    (outdir / f"{prefix}_report.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )

def run_cli(parser, processor, prefix):
    parser.add_argument("--csv", required=True, help="Input CSV file")
    parser.add_argument("--output", default=f"{prefix}_output")
    args = parser.parse_args()
    raw = pd.read_csv(args.csv)
    events = processor(raw)
    if events.empty:
        raise SystemExit("Tidak ada baris event valid. Periksa kolom dan data CSV.")
    reaction = event_reaction(raw)
    save_outputs(events, reaction, args.output, prefix)
    print(f"{prefix.upper()} analysis selesai. Output: {Path(args.output).resolve()}")

"""NFP ANALYST ENGINE
CSV wajib: release_time, payroll_actual, payroll_forecast
Opsional: ahe_actual, ahe_forecast, unemployment_actual, unemployment_forecast,
          previous_payroll, market_time, market_close
Angka payroll harus konsisten satuan (misalnya ribu jobs)."""
def process(df):
    x = df.copy()
    required = ["release_time", "payroll_actual", "payroll_forecast"]
    missing = [c for c in required if c not in x]
    if missing: raise ValueError(f"Kolom wajib hilang: {missing}")
    numeric = ["payroll_actual","payroll_forecast","ahe_actual","ahe_forecast",
               "unemployment_actual","unemployment_forecast","previous_payroll"]
    for c in numeric:
        if c not in x: x[c] = np.nan
        x[c] = pd.to_numeric(x[c], errors="coerce")
    x["release_time"] = pd.to_datetime(x.release_time, utc=True, errors="coerce")
    x = x.dropna(subset=["release_time","payroll_actual","payroll_forecast"])
    x = x.sort_values("release_time").reset_index(drop=True)
    x["payroll_surprise"] = x.payroll_actual - x.payroll_forecast
    x["payroll_z"] = prior_zscore(x.payroll_surprise)
    x["ahe_surprise"] = x.ahe_actual - x.ahe_forecast
    x["unemployment_surprise"] = x.unemployment_actual - x.unemployment_forecast
    # Higher unemployment is treated as weaker labor-market information.
    x["labor_score"] = np.sign(x.payroll_surprise)
    x["labor_score"] += np.where(x.ahe_surprise.notna(), np.sign(x.ahe_surprise), 0)
    x["labor_score"] -= np.where(x.unemployment_surprise.notna(), np.sign(x.unemployment_surprise), 0)
    x["labor_read"] = np.select(
        [x.labor_score >= 2, x.labor_score <= -2],
        ["LABOR DATA STRONGER", "LABOR DATA WEAKER"], default="MIXED / MODERATE SIGNAL")
    x["surprise_strength"] = pd.cut(
        x.payroll_z, [-np.inf,-2,-1,1,2,np.inf],
        labels=["EXTREME NEGATIVE","NEGATIVE","NORMAL RANGE","POSITIVE","EXTREME POSITIVE"])
    return x

if __name__ == "__main__":
    p=argparse.ArgumentParser(description="NFP Analyst Engine")
    run_cli(p, process, "nfp")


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

"""PPI ANALYST ENGINE
CSV wajib: release_time, ppi_mom_actual, ppi_mom_forecast
Opsional: core_ppi_actual, core_ppi_forecast, ppi_yoy_actual, ppi_yoy_forecast,
          previous_ppi_mom, market_time, market_close.
PPI mengukur harga yang diterima produsen; jangan disamakan dengan CPI."""
def process(df):
    x=df.copy()
    required=["release_time","ppi_mom_actual","ppi_mom_forecast"]
    missing=[c for c in required if c not in x]
    if missing: raise ValueError(f"Kolom wajib hilang: {missing}")
    cols=["ppi_mom_actual","ppi_mom_forecast","core_ppi_actual","core_ppi_forecast",
          "ppi_yoy_actual","ppi_yoy_forecast","previous_ppi_mom"]
    for c in cols:
        if c not in x: x[c]=np.nan
        x[c]=pd.to_numeric(x[c],errors="coerce")
    x["release_time"]=pd.to_datetime(x.release_time,utc=True,errors="coerce")
    x=x.dropna(subset=["release_time","ppi_mom_actual","ppi_mom_forecast"])
    x=x.sort_values("release_time").reset_index(drop=True)
    x["headline_surprise"]=x.ppi_mom_actual-x.ppi_mom_forecast
    x["core_surprise"]=x.core_ppi_actual-x.core_ppi_forecast
    x["yoy_surprise"]=x.ppi_yoy_actual-x.ppi_yoy_forecast
    x["headline_z"]=prior_zscore(x.headline_surprise)
    x["ppi_read"]=np.select(
        [x.headline_z>=1,x.headline_z<=-1],
        ["PRODUCER INFLATION HOTTER","PRODUCER INFLATION COOLER"],
        default="NEAR CONSENSUS / HISTORY INSUFFICIENT")
    x["core_confirmation"]=np.select(
        [x.core_surprise>0,x.core_surprise<0],
        ["CORE PPI ALSO HOTTER","CORE PPI COOLER"],default="CORE IN LINE / MISSING")
    x["cpi_link_note"]="PPI dapat memberi konteks tekanan biaya produsen, tetapi pass-through ke CPI tidak otomatis."
    return x

if __name__=="__main__":
    p=argparse.ArgumentParser(description="PPI Analyst Engine")
    run_cli(p,process,"ppi")

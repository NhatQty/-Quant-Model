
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

"""FOMC ANALYST ENGINE
CSV wajib: meeting_time, target_midpoint_before, target_midpoint_after
Opsional: market_time, market_close, fed_funds_prob_cut, fed_funds_prob_hold,
          fed_funds_prob_hike, us2y_before, us2y_after, us10y_before, us10y_after,
          dxy_before, dxy_after.
Probabilitas dalam skala 0-100 atau 0-1, gunakan satu skala secara konsisten.
Satu baris = satu rapat FOMC."""
def process(df):
    x=df.copy()
    required=["meeting_time","target_midpoint_before","target_midpoint_after"]
    missing=[c for c in required if c not in x]
    if missing: raise ValueError(f"Kolom wajib hilang: {missing}")
    nums=["target_midpoint_before","target_midpoint_after","fed_funds_prob_cut",
          "fed_funds_prob_hold","fed_funds_prob_hike","us2y_before","us2y_after",
          "us10y_before","us10y_after","dxy_before","dxy_after"]
    for c in nums:
        if c not in x: x[c]=np.nan
        x[c]=pd.to_numeric(x[c],errors="coerce")
    x["meeting_time"]=pd.to_datetime(x.meeting_time,utc=True,errors="coerce")
    x["release_time"]=x["meeting_time"]  # alias for shared post-meeting event-study routine
    x=x.dropna(subset=["meeting_time","target_midpoint_before","target_midpoint_after"])
    x=x.sort_values("meeting_time").reset_index(drop=True)
    x["target_change_bps"]=(x.target_midpoint_after-x.target_midpoint_before)*100
    x["us2y_change_bps"]=(x.us2y_after-x.us2y_before)*100
    x["us10y_change_bps"]=(x.us10y_after-x.us10y_before)*100
    x["dxy_change_pct"]=(x.dxy_after/x.dxy_before-1)*100
    x["policy_action"]=np.select(
        [x.target_change_bps<0,x.target_change_bps>0],
        ["RATE CUT","RATE HIKE"],default="NO CHANGE")
    # Policy surprise should be evaluated against market-implied expectations
    # recorded BEFORE the meeting; probabilities are not inferred from outcome.
    if x[["fed_funds_prob_cut","fed_funds_prob_hold","fed_funds_prob_hike"]].notna().any().any():
        probs=x[["fed_funds_prob_cut","fed_funds_prob_hold","fed_funds_prob_hike"]]
        x["probability_sum"]=probs.sum(axis=1,min_count=1)
        x["probability_check"]=np.where(
            x.probability_sum.between(0.98,1.02) | x.probability_sum.between(98,102),
            "PROBABILITIES SUM TO APPROX. 100%",
            "CHECK SCALE / MISSING OUTCOMES")
    x["market_confirmation"]=np.select(
        [x.us2y_change_bps>0,x.us2y_change_bps<0],
        ["2Y YIELD ROSE","2Y YIELD FELL"],default="2Y YIELD FLAT / MISSING")
    x["framework_note"]="Interpret decision, statement, projections/dots, press conference and market pricing together."
    return x

if __name__=="__main__":
    p=argparse.ArgumentParser(description="FOMC Analyst Engine")
    run_cli(p,process,"fomc")

"""Phase 6: simple backtest of KPI rules (sanity check, not optimisation).

Mechanics
  - At each quarter-end (from 2021-12-31, when TTM KPIs exist) each strategy
    picks stocks from the universe using only information known then.
  - Holding period 1 year, rebalanced quarterly with 4 overlapping tranches:
    the portfolio in a quarter is the average of the tranches formed in the
    last 4 quarters (each tranche equal-weighted).
  - Quarterly stock returns come straight from daily prices, so a holding
    keeps earning returns even if its fundamentals stop updating. A stock
    that stops trading earns its return up to the last price; after that it
    drops out and the tranche is spread over the remaining names.
  - Costs: 0.25% one-way, i.e. 0.5% per tranche per year (0.125% per quarter).

Strategies
  Benchmarks:  SPY; universe equal-weight
  A priori rules (defined before looking at this data):
      large_caps      top 20% by market cap
      value_ebit_ev   cheapest 20% by EBIT/EV
      magic_formula   Greenblatt: top 20% by rank(EBIT/EV) + rank(ROIC)
  Rules derived from this data's Phase 4/5 findings (IN-SAMPLE, hindsight):
      quality_screen  market cap >= $1.5B, EBIT > 0, FCF > 0, P/S <= 6,
                      0 < P/B <= 5, 0.5 <= quick ratio <= 3
      quality_no_size the same without the market cap filter
  Out-of-sample model (walk-forward predictions from Phase 5, 2023-06 on):
      lightgbm_top20  top 20% by LightGBM prediction

Run from the project root:
    python -m src.backtest
Output: results/backtest/*.csv
"""
import warnings

import numpy as np
import pandas as pd

from src.config import ROOT
from src.factors import load_factors
from src.prices import load_daily_prices

START = "2021-12-31"
COST_PER_QUARTER = 0.00125
TRANCHES = 4
OUT_DIR = ROOT / "results" / "backtest"
SUB_PERIODS = {"2022 (rate shock)": ("2022-01-01", "2022-12-31"),
               "2023-24": ("2023-01-01", "2024-12-31"),
               "2025-26": ("2025-01-01", "2026-12-31")}


# --------------------------------------------------------------------------
# Quarterly stock returns from daily prices
# --------------------------------------------------------------------------
def quarterly_returns() -> pd.DataFrame:
    """date x ticker matrix: return from quarter-end `date` to the next one."""
    px = load_daily_prices()
    last_day = px.Date.max()
    qe = pd.date_range("2021-12-31", last_day, freq="QE")
    wide = px.pivot_table(index="Date", columns="Ticker", values="Close")
    at_qe = wide.reindex(wide.index.union(qe)).ffill(limit=10).reindex(qe)
    # Last price of series that stop trading (delisted) counts as the exit
    last_date = wide.apply(lambda s: s.last_valid_index())
    last_px = wide.ffill().iloc[-1]
    source = px.groupby("Ticker").Source.first()
    source_end = px.groupby("Source").Date.max()
    truncated = last_date >= source.map(source_end).reindex(last_date.index) - pd.Timedelta(days=10)
    ret = at_qe.shift(-1) / at_qe - 1
    for t in wide.columns[~truncated.reindex(wide.columns).fillna(False).to_numpy()]:
        ld = last_date[t]
        q = qe[(qe < ld) & (qe + pd.offsets.QuarterEnd(1) > ld)]
        if len(q) and pd.isna(ret.at[q[0], t]):
            ret.at[q[0], t] = last_px[t] / at_qe.at[q[0], t] - 1
    return ret.iloc[:-1]  # last row has no next quarter


# --------------------------------------------------------------------------
# Strategies: date -> list of tickers
# --------------------------------------------------------------------------
def _top(df: pd.DataFrame, col: str, frac: float = 0.2) -> list[str]:
    d = df.dropna(subset=[col])
    return d.nlargest(max(1, int(len(d) * frac)), col).ticker.tolist()


def selections(f: pd.DataFrame, lgb_preds: pd.DataFrame | None) -> dict[str, dict]:
    u = f[f.in_universe & (f.date >= START)].copy()
    u["fcf_pos"] = u.fcf_yield > 0
    sel = {name: {} for name in ["universe_ew", "large_caps", "value_ebit_ev", "magic_formula",
                                 "quality_screen", "quality_no_size", "lightgbm_top20"]}
    for d, g in u.groupby("date"):
        sel["universe_ew"][d] = g.ticker.tolist()
        sel["large_caps"][d] = _top(g, "market_cap")
        sel["value_ebit_ev"][d] = _top(g[g.ebit_ev.notna()], "ebit_ev")
        mf = g.dropna(subset=["ebit_ev", "roic"]).copy()
        mf["score"] = mf.ebit_ev.rank() + mf.roic.rank()
        sel["magic_formula"][d] = _top(mf, "score")
        q = ((g.ebit_ev > 0) & g.fcf_pos & (g.ps <= 6) & (g.pb > 0) & (g.pb <= 5)
             & g.quick_ratio.between(0.5, 3))
        sel["quality_no_size"][d] = g[q].ticker.tolist()
        sel["quality_screen"][d] = g[q & (g.market_cap >= 1.5e9)].ticker.tolist()
        if lgb_preds is not None and d in set(lgb_preds.date):
            p = lgb_preds[lgb_preds.date == d]
            sel["lightgbm_top20"][d] = _top(p, "lightgbm")
    return sel


# --------------------------------------------------------------------------
# Portfolio returns
# --------------------------------------------------------------------------
def portfolio_returns(picks: dict, rets: pd.DataFrame) -> pd.Series:
    """Quarterly return of the overlapping-tranche portfolio, after costs."""
    out = {}
    for i, q in enumerate(rets.index):
        tranche_rets = []
        for k in range(TRANCHES):
            if i - k < 0:
                break
            formed = rets.index[i - k]
            names = [t for t in picks.get(formed, []) if t in rets.columns]
            if names:
                r = rets.loc[q, names].dropna()
                if len(r):
                    tranche_rets.append(r.mean())
        if tranche_rets:
            out[q] = np.mean(tranche_rets) - COST_PER_QUARTER
    s = pd.Series(out)
    s.index = s.index + pd.offsets.QuarterEnd(1)  # label by the quarter's end date
    return s


def spy_returns(rets: pd.DataFrame) -> pd.Series:
    s = rets["SPY"].copy()
    s.index = s.index + pd.offsets.QuarterEnd(1)
    return s


def stats(r: pd.Series) -> dict:
    r = r.dropna()
    if r.empty:
        return {}
    growth = (1 + r).cumprod()
    years = len(r) / 4
    dd = growth / growth.cummax() - 1
    vol = r.std() * 2
    cagr = growth.iloc[-1] ** (1 / years) - 1
    return {"start": r.index[0].strftime("%Y-%m"), "end": r.index[-1].strftime("%Y-%m"),
            "quarters": len(r), "total_return": growth.iloc[-1] - 1, "cagr": cagr,
            "volatility": vol, "return_per_risk": cagr / vol if vol else np.nan,
            "max_drawdown_q": dd.min(), "best_q": r.max(), "worst_q": r.min()}


def run():
    f = load_factors()
    rets = quarterly_returns()
    lgb_file = ROOT / "results" / "ml" / "oos_predictions.parquet"
    lgb_preds = pd.read_parquet(lgb_file) if lgb_file.exists() else None
    sel = selections(f, lgb_preds)

    series = {"SPY": spy_returns(rets)}
    holdings = {}
    for name, picks in sel.items():
        if picks:
            series[name] = portfolio_returns(picks, rets)
            holdings[name] = np.mean([len(v) for v in picks.values()])
    q = pd.DataFrame(series)
    q = q[q.index >= q["universe_ew"].first_valid_index()]

    full = pd.DataFrame({k: stats(v) for k, v in q.items()}).T
    full["avg_holdings"] = pd.Series(holdings).round(0)
    def period_return(s: pd.Series) -> float:
        # Only report a period if the strategy existed for all of it
        return (1 + s).prod() - 1 if len(s) and s.notna().all() else np.nan
    sub = pd.DataFrame({
        name: {k: period_return(q.loc[a:b, k]) for k in q.columns}
        for name, (a, b) in SUB_PERIODS.items()})
    # Fair comparison for the OOS model: same window for everyone
    oos_start = q["lightgbm_top20"].first_valid_index() if "lightgbm_top20" in q else None
    oos = (pd.DataFrame({k: stats(v.loc[oos_start:]) for k, v in q.items()}).T
           if oos_start is not None else pd.DataFrame())

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    q.to_csv(OUT_DIR / "quarterly_returns.csv")
    full.to_csv(OUT_DIR / "summary_full_period.csv")
    sub.to_csv(OUT_DIR / "sub_periods.csv")
    if len(oos):
        oos.to_csv(OUT_DIR / "summary_oos_window.csv")
    return q, full, sub, oos


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    pd.set_option("display.width", 250)
    q, full, sub, oos = run()
    pct = ["total_return", "cagr", "volatility", "max_drawdown_q", "best_q", "worst_q"]
    show = lambda d: d.assign(**{c: (d[c].astype(float) * 100).round(1) for c in pct if c in d})
    print("Full period (returns in %):")
    print(show(full).to_string())
    print("\nSub-periods, total return in %:")
    print((sub * 100).round(1).to_string())
    if len(oos):
        print("\nSame window as the out-of-sample LightGBM (returns in %):")
        print(show(oos).to_string())

"""Phase 4: classical factor analysis of the KPIs.

For each KPI and each quarter-end date (universe only):
  - IC: Spearman rank correlation between the KPI and the forward return.
    Summarised as mean IC, Newey-West t-stat (the 1-year returns of
    consecutive quarters overlap, so plain t-stats would be too optimistic)
    and hit rate (share of dates with IC > 0).
  - Quintile portfolios: equal-weighted forward return of each KPI quintile,
    as excess over the date's universe average. Q5 = highest KPI value.
  - Stability: mean IC in 2021-22 vs 2023-25 (by snapshot date).
And jointly:
  - Fama-MacBeth: per date, regress the return rank on all KPI ranks
    (missing -> 0.5, neutral) and average the coefficients over dates.

Run from the project root:
    python -m src.analysis            # 1-year target
    python -m src.analysis ret_fwd_1q # other horizon
Output: results/<target>/*.csv
"""
import sys
import warnings

import numpy as np
import pandas as pd

from src.config import ROOT
from src.factors import analysed_kpis, kpi_table, load_factors

MIN_OBS_PER_DATE = 50
N_QUANTILES = 5
RESULTS_DIR = ROOT / "results"
NW_LAGS = {"ret_fwd_1q": 0, "ret_fwd_4q": 3, "ret_fwd_8q": 7}  # overlap in quarters - 1
SPLIT_DATE = "2023-01-01"


def newey_west_t(x: pd.Series, lags: int) -> float:
    """t-stat of the mean of x with Newey-West (Bartlett) standard errors."""
    x = x.dropna().to_numpy()
    n = len(x)
    if n < 3:
        return np.nan
    e = x - x.mean()
    var = e @ e / n
    for lag in range(1, min(lags, n - 1) + 1):
        w = 1 - lag / (lags + 1)
        var += 2 * w * (e[lag:] @ e[:-lag]) / n
    return x.mean() / np.sqrt(var / n) if var > 0 else np.nan


def prepare(target: str) -> pd.DataFrame:
    f = load_factors()
    f = f[f.in_universe & f[target].notna()].copy()
    # Winsorize the return per date (1/99%) so a few +500% stocks don't
    # dominate the quintile averages. ICs are rank-based and unaffected.
    q = f.groupby("date")[target].quantile([0.01, 0.99]).unstack()
    f = f.join(q, on="date")
    f["ret"] = f[target].clip(f[0.01], f[0.99])
    f["ret_excess"] = f.ret - f.groupby("date").ret.transform("mean")
    return f.drop(columns=[0.01, 0.99])


def ic_series(f: pd.DataFrame, kpi: str) -> pd.Series:
    def one(g: pd.DataFrame) -> float:
        g = g[[kpi, "ret"]].dropna()
        if len(g) < MIN_OBS_PER_DATE:
            return np.nan
        return g[kpi].rank().corr(g.ret.rank())  # Spearman = Pearson on ranks
    return f.groupby("date")[[kpi, "ret"]].apply(one).dropna()


def size_adjusted_ic_series(f: pd.DataFrame, kpi: str) -> pd.Series:
    """IC after removing the size effect: per date, regress both the KPI rank
    and the return rank on the market-cap rank and correlate the residuals.
    Answers: among companies of similar size, does the KPI still matter?"""
    def one(g: pd.DataFrame) -> float:
        g = g[[kpi, "ret", "log_market_cap"]].dropna()
        if len(g) < MIN_OBS_PER_DATE or kpi == "log_market_cap":
            return np.nan
        r = g.rank()
        s = r.log_market_cap - r.log_market_cap.mean()
        resid = lambda y: (y - y.mean()) - s * ((y - y.mean()) @ s) / (s @ s)
        return resid(r[kpi]).corr(resid(r.ret))
    return f.groupby("date")[[kpi, "ret", "log_market_cap"]].apply(one).dropna()


def quintile_returns(f: pd.DataFrame, kpi: str) -> pd.Series:
    """Median forward return per KPI quintile, in excess of the date's
    universe median, averaged over dates. Medians, because a few extreme
    winners (often loss-making small caps) otherwise dominate the means."""
    g = f[["date", kpi, "ret"]].dropna()
    counts = g.groupby("date")[kpi].transform("size")
    g = g[counts >= MIN_OBS_PER_DATE].copy()
    g["q"] = g.groupby("date")[kpi].transform(
        lambda s: pd.qcut(s.rank(method="first"), N_QUANTILES, labels=False) + 1)
    by_date = g.groupby(["date", "q"]).ret.median().unstack()
    by_date = by_date.sub(g.groupby("date").ret.median(), axis=0)
    return by_date.mean()  # average over dates


def ic_summary(f: pd.DataFrame, target: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, ics = [], {}
    lags = NW_LAGS.get(target, 3)
    for kpi in analysed_kpis():
        ic = ic_series(f, kpi)
        ics[kpi] = ic
        qr = quintile_returns(f, kpi)
        ic_sa = size_adjusted_ic_series(f, kpi)
        early, late = ic[ic.index < SPLIT_DATE], ic[ic.index >= SPLIT_DATE]
        rows.append({
            "kpi": kpi,
            "n_dates": len(ic),
            "avg_companies": f.groupby("date")[kpi].count().loc[ic.index].mean().round(0),
            "mean_ic": ic.mean(),
            "t_stat_nw": newey_west_t(ic, lags),
            "hit_rate": (ic > 0).mean(),
            "ic_size_adj": ic_sa.mean() if len(ic_sa) else np.nan,
            "t_size_adj": newey_west_t(ic_sa, lags) if len(ic_sa) else np.nan,
            "ic_2021_22": early.mean(),
            "ic_2023_25": late.mean(),
            **{f"Q{int(k)}": v for k, v in qr.items()},
            "Q5_minus_Q1": qr.get(N_QUANTILES, np.nan) - qr.get(1, np.nan),
        })
    labels = kpi_table().set_index("name")[["label", "group"]]
    summary = (pd.DataFrame(rows).set_index("kpi").join(labels)
               .sort_values("mean_ic", ascending=False))
    return summary, pd.DataFrame(ics)


def fama_macbeth(f: pd.DataFrame, target: str) -> pd.DataFrame:
    kpis = analysed_kpis()
    ranks = f.groupby("date")[kpis].rank(pct=True).fillna(0.5)
    y = f.groupby("date").ret.rank(pct=True)
    coefs = {}
    for d, idx in f.groupby("date").groups.items():
        if len(idx) < MIN_OBS_PER_DATE:
            continue
        X = np.column_stack([np.ones(len(idx)), ranks.loc[idx].to_numpy()])
        beta, *_ = np.linalg.lstsq(X, y.loc[idx].to_numpy(), rcond=None)
        coefs[d] = beta[1:]
    c = pd.DataFrame(coefs, index=kpis).T
    lags = NW_LAGS.get(target, 3)
    out = pd.DataFrame({"coef": c.mean(),
                        "t_stat_nw": c.apply(lambda s: newey_west_t(s, lags))})
    return out.sort_values("t_stat_nw", ascending=False)


def run(target: str = "ret_fwd_4q") -> tuple[pd.DataFrame, pd.DataFrame]:
    f = prepare(target)
    summary, ics = ic_summary(f, target)
    fm = fama_macbeth(f, target)
    out = RESULTS_DIR / target
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "kpi_summary.csv")
    ics.to_csv(out / "ic_by_date.csv")
    fm.to_csv(out / "fama_macbeth.csv")
    return summary, fm


if __name__ == "__main__":
    # Dates where a KPI is constant (e.g. nobody pays dividends in a small
    # subset) give NaN correlations; they're dropped, the warning is noise.
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    target = sys.argv[1] if len(sys.argv) > 1 else "ret_fwd_4q"
    summary, fm = run(target)
    pd.set_option("display.width", 250)
    cols = ["label", "n_dates", "avg_companies", "mean_ic", "t_stat_nw", "hit_rate",
            "ic_size_adj", "t_size_adj", "ic_2021_22", "ic_2023_25",
            "Q1", "Q2", "Q3", "Q4", "Q5"]
    print(f"Target: {target}\n")
    print(summary[cols].round(3).to_string())
    print("\nFama-MacBeth (all KPIs jointly, rank on rank):")
    print(fm.round(3).to_string())

"""Phase 3a: standard financial-statement KPIs, as found on e.g. Börsdata.

Every KPI is computed from the point-in-time panel (latest published report
at each quarter-end; flows are TTM, balance items are the latest quarter).

Valuation KPIs are stored the way you'd see them (P/E, EV/EBIT, ...) *and*
as yields (E/P, EBIT/EV, ...). The analysis uses the yields: they are
monotonic (higher = cheaper) and stay meaningful when earnings are negative,
whereas a P/E of -5 and +5 are not "close".

Run from the project root:
    python -m src.factors
Output: data/processed/factors.parquet
"""
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR
from src.panel import load_panel

FACTORS_FILE = PROCESSED_DIR / "factors.parquet"
TAX_RATE = 0.21  # US federal rate, for a simple NOPAT in ROIC


# --------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------
def _pos(s: pd.Series) -> pd.Series:
    """Denominator that must be positive to make sense (else NaN)."""
    return s.where(s > 0)


def _growth(now: pd.Series, before: pd.Series) -> pd.Series:
    """Year-over-year growth; undefined when the base is <= 0."""
    return now / _pos(before) - 1


def add_items(p: pd.DataFrame) -> pd.DataFrame:
    """Derived line items used by several KPIs."""
    p = p.copy()
    zero_if_missing = ["bal_short_term_debt", "bal_long_term_debt", "cf_dividends_paid_ttm",
                       "bal_short_term_debt_lag4", "bal_long_term_debt_lag4"]
    for c in zero_if_missing:  # SimFin leaves these blank when they are zero
        p[c] = p[c].fillna(0)

    p["net_income"] = p.inc_net_income_common_ttm
    p["revenue"] = p.inc_revenue_ttm
    p["ebit"] = p.inc_operating_income_loss_ttm
    p["ebitda"] = p.ebit + p.cf_depreciation_amortization_ttm
    p["ocf"] = p.cf_net_cash_from_operating_activities_ttm
    p["capex"] = -p.cf_change_in_fixed_assets_intangibles_ttm  # positive = spending
    p["fcf"] = p.ocf - p.capex
    p["dividends"] = -p.cf_dividends_paid_ttm                  # positive = paid out
    p["debt"] = p.bal_short_term_debt + p.bal_long_term_debt
    p["cash"] = p.bal_cash_cash_equivalents_short_term_investments
    p["net_debt"] = p.debt - p.cash
    p["equity"] = p.bal_total_equity
    p["assets"] = p.bal_total_assets
    p["ev"] = p.market_cap + p.net_debt
    p["shares"] = p.bal_shares_diluted
    p["eps"] = p.net_income / _pos(p.shares)
    p["eps_lag4"] = p.inc_net_income_common_ttm_lag4 / _pos(p.bal_shares_diluted_lag4)
    return p


# --------------------------------------------------------------------------
# KPI definitions
# --------------------------------------------------------------------------
@dataclass
class KPI:
    name: str           # column name
    label: str          # as shown on Börsdata (Swedish name in parentheses)
    group: str
    func: Callable[[pd.DataFrame], pd.Series]
    analyse: bool = True  # False = display only (the yield version is analysed)


KPIS: list[KPI] = [
    # --- Valuation (display) --------------------------------------------
    KPI("pe", "P/E", "valuation", lambda p: p.market_cap / _pos(p.net_income), False),
    KPI("ps", "P/S", "valuation", lambda p: p.market_cap / _pos(p.revenue), False),
    KPI("pb", "P/B", "valuation", lambda p: p.market_cap / _pos(p.equity), False),
    KPI("pfcf", "P/FCF", "valuation", lambda p: p.market_cap / _pos(p.fcf), False),
    KPI("ev_ebit", "EV/EBIT", "valuation", lambda p: _pos(p.ev) / _pos(p.ebit), False),
    KPI("ev_ebitda", "EV/EBITDA", "valuation", lambda p: _pos(p.ev) / _pos(p.ebitda), False),
    KPI("ev_s", "EV/S", "valuation", lambda p: _pos(p.ev) / _pos(p.revenue), False),
    # --- Valuation (analysed, as yields: higher = cheaper) --------------
    KPI("earnings_yield", "E/P (1 / P/E)", "valuation", lambda p: p.net_income / p.market_cap),
    KPI("sales_yield", "S/P (1 / P/S)", "valuation", lambda p: p.revenue / p.market_cap),
    KPI("book_yield", "B/P (1 / P/B)", "valuation", lambda p: p.equity / p.market_cap),
    KPI("fcf_yield", "FCF/P (1 / P/FCF)", "valuation", lambda p: p.fcf / p.market_cap),
    KPI("ebit_ev", "EBIT/EV (1 / EV/EBIT)", "valuation", lambda p: p.ebit / _pos(p.ev)),
    KPI("ebitda_ev", "EBITDA/EV (1 / EV/EBITDA)", "valuation", lambda p: p.ebitda / _pos(p.ev)),
    KPI("dividend_yield", "Dividend yield (Direktavkastning)", "valuation",
        lambda p: p.dividends / p.market_cap),
    # --- Profitability --------------------------------------------------
    KPI("roe", "ROE", "profitability", lambda p: p.net_income / _pos(p.equity)),
    KPI("roa", "ROA", "profitability", lambda p: p.net_income / _pos(p.assets)),
    KPI("roic", "ROIC", "profitability",
        lambda p: p.ebit * (1 - TAX_RATE) / _pos(p.equity + p.net_debt)),
    KPI("gross_margin", "Gross margin (Bruttomarginal)", "profitability",
        lambda p: p.inc_gross_profit_ttm / _pos(p.revenue)),
    KPI("operating_margin", "Operating margin (Rörelsemarginal)", "profitability",
        lambda p: p.ebit / _pos(p.revenue)),
    KPI("net_margin", "Net margin (Vinstmarginal)", "profitability",
        lambda p: p.net_income / _pos(p.revenue)),
    KPI("fcf_margin", "FCF margin (FCF-marginal)", "profitability",
        lambda p: p.fcf / _pos(p.revenue)),
    KPI("cash_conversion", "OCF / net income (Kassaflöde/vinst)", "profitability",
        lambda p: p.ocf / _pos(p.net_income)),
    # --- Financial strength --------------------------------------------
    KPI("equity_ratio", "Equity ratio (Soliditet)", "financial_strength",
        lambda p: p.equity / _pos(p.assets)),
    KPI("net_debt_ebitda", "Net debt / EBITDA (Nettoskuld/EBITDA)", "financial_strength",
        lambda p: p.net_debt / _pos(p.ebitda)),
    KPI("net_debt_equity", "Net debt / equity (Skuldsättningsgrad)", "financial_strength",
        lambda p: p.net_debt / _pos(p.equity)),
    KPI("current_ratio", "Current ratio (Balanslikviditet)", "financial_strength",
        lambda p: p.bal_total_current_assets / _pos(p.bal_total_current_liabilities)),
    KPI("quick_ratio", "Quick ratio (Kassalikviditet)", "financial_strength",
        lambda p: (p.bal_total_current_assets - p.bal_inventories.fillna(0))
        / _pos(p.bal_total_current_liabilities)),
    # --- Growth (year over year, TTM vs TTM a year earlier) -------------
    KPI("revenue_growth", "Revenue growth (Omsättningstillväxt)", "growth",
        lambda p: _growth(p.revenue, p.inc_revenue_ttm_lag4)),
    KPI("ebit_growth", "EBIT growth (Rörelseresultattillväxt)", "growth",
        lambda p: _growth(p.ebit, p.inc_operating_income_loss_ttm_lag4)),
    KPI("eps_growth", "EPS growth (Vinst/aktie-tillväxt)", "growth",
        lambda p: _growth(p.eps, p.eps_lag4)),
    KPI("equity_growth", "Equity growth (Eget kapital-tillväxt)", "growth",
        lambda p: _growth(p.equity, p.bal_total_equity_lag4)),
    KPI("share_change", "Change in share count (Antal aktier, förändring)", "growth",
        lambda p: _growth(p.shares, p.bal_shares_diluted_lag4)),
    # --- Size ------------------------------------------------------------
    KPI("log_market_cap", "Market cap, log (Börsvärde)", "size",
        lambda p: np.log(_pos(p.market_cap))),
]

ID_COLS = ["date", "ticker", "company", "sector", "industry", "report_date",
           "publish_date", "in_universe", "market_cap", "price"]
TARGET_COLS = ["ret_fwd_1q", "ret_fwd_4q", "ret_fwd_8q",
               "ret_fwd_1q_delisted", "ret_fwd_4q_delisted", "ret_fwd_8q_delisted"]


def analysed_kpis() -> list[str]:
    return [k.name for k in KPIS if k.analyse]


def kpi_table() -> pd.DataFrame:
    return pd.DataFrame([(k.name, k.label, k.group, k.analyse) for k in KPIS],
                        columns=["name", "label", "group", "analysed"])


def build_factors() -> pd.DataFrame:
    p = add_items(load_panel())
    out = p[ID_COLS + TARGET_COLS].copy()
    for k in KPIS:
        out[k.name] = k.func(p).replace([np.inf, -np.inf], np.nan)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out.to_parquet(FACTORS_FILE, index=False)
    return out


def load_factors() -> pd.DataFrame:
    if not FACTORS_FILE.exists():
        raise FileNotFoundError(f"{FACTORS_FILE} missing. Run: python -m src.factors")
    return pd.read_parquet(FACTORS_FILE)


def cross_sectional_rank(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Percentile rank (0-1) of each column within each date. Robust to
    outliers, so no winsorizing needed for rank-based analysis."""
    return df.groupby("date")[cols].rank(pct=True)


if __name__ == "__main__":
    f = build_factors()
    u = f[f.in_universe & f.ret_fwd_4q.notna()]
    print(f"factors: {len(f):,} rows, {len(KPIS)} KPIs -> {FACTORS_FILE.name}")
    print(f"universe rows with a 1-year target: {len(u):,}\n")
    t = kpi_table().set_index("name")
    t["coverage"] = u[t.index].notna().mean().round(2)
    t["median"] = u[t.index].median().round(3)
    print(t.to_string())

"""Phase 2: point-in-time quarterly panel.

One row per (quarter-end date, ticker) with:
  - the latest fundamentals *published* before that date (TTM for flow items,
    latest quarter for balance-sheet items, plus the same values one year
    earlier with suffix _lag4 for growth factors),
  - price, market cap, sector,
  - forward total returns over 1, 4 and 8 quarters (targets),
  - an `in_universe` flag (filters can be changed without rebuilding).

Run from the project root:
    python -m src.panel
Output: data/processed/panel.parquet
"""
import re

import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR
from src.prices import load_daily_prices
from src.simfin_data import load_table

FIRST_DATE = "2020-09-30"  # first reports in the CSV snapshot are published ~2020-08
PUBLISH_LAG_DAYS = 3          # treat a report as known 3 days after its publish date
MAX_STALENESS_DAYS = 270      # ignore fundamentals whose period ended > ~9 months earlier
MIN_MARKET_CAP = 300e6
EXCLUDED_SECTORS = {"Financial Services"}
HORIZONS = {"ret_fwd_1q": 1, "ret_fwd_4q": 4, "ret_fwd_8q": 8}
PANEL_FILE = PROCESSED_DIR / "panel.parquet"

_META = ["Ticker", "Report Date", "SimFinId", "Currency", "Fiscal Year",
         "Fiscal Period", "Publish Date", "Restated Date"]


def snake(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


# --------------------------------------------------------------------------
# Fundamentals
# --------------------------------------------------------------------------
def _prefixed(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    df = df.drop(columns=["SimFinId", "Currency", "Fiscal Year", "Fiscal Period",
                          "Restated Date"])
    df = df.rename(columns={"Publish Date": f"{prefix}publish"})
    values = [c for c in df.columns if c not in ("Ticker", "Report Date", f"{prefix}publish")]
    return df.rename(columns={c: prefix + snake(c) for c in values})


def build_fundamentals() -> pd.DataFrame:
    """One row per (Ticker, Report Date) with TTM flows, balance items and
    year-earlier (_lag4) values. Publish date = latest of the three statements."""
    inc = _prefixed(load_table("income"), "inc_")
    bal = _prefixed(load_table("balance"), "bal_")
    cf = _prefixed(load_table("cashflow"), "cf_")
    f = (inc.merge(bal, on=["Ticker", "Report Date"], how="outer")
            .merge(cf, on=["Ticker", "Report Date"], how="outer")
            .sort_values(["Ticker", "Report Date"]).reset_index(drop=True))
    f["publish_date"] = f[["inc_publish", "bal_publish", "cf_publish"]].max(axis=1)
    f = f.drop(columns=["inc_publish", "bal_publish", "cf_publish"])

    g = f.groupby("Ticker", sort=False)
    # TTM only where the last 4 reports are consecutive quarters (~273 days apart)
    span = (f["Report Date"] - g["Report Date"].shift(3)).dt.days
    ttm_ok = span.between(250, 300)
    flow_cols = [c for c in f.columns if c.startswith(("inc_", "cf_")) and "shares" not in c]
    ttm = g[flow_cols].rolling(4, min_periods=4).sum().reset_index(level=0, drop=True)
    f[[c + "_ttm" for c in flow_cols]] = ttm.where(ttm_ok, np.nan).values
    f = f.rename(columns={c: c + "_q" for c in flow_cols})  # keep the single quarter too

    # Year-earlier values for growth factors (4 reports back, ~1 year apart)
    lag_cols = [c for c in f.columns if c.endswith("_ttm") or c.startswith("bal_")]
    lag = g[lag_cols].shift(4)
    lag_ok = (f["Report Date"] - g["Report Date"].shift(4)).dt.days.between(340, 390)
    f[[c + "_lag4" for c in lag_cols]] = lag.where(lag_ok, np.nan).values
    return f


# --------------------------------------------------------------------------
# Prices and market cap
# --------------------------------------------------------------------------
def quarter_ends(last_price_date: pd.Timestamp) -> pd.DatetimeIndex:
    return pd.date_range(FIRST_DATE, last_price_date, freq="QE")


def _asof_lookup(daily: pd.DataFrame, dates: pd.DataFrame, value: str,
                 out: str, tolerance_days: int = 10,
                 direction: str = "backward") -> pd.DataFrame:
    """For each (Ticker, Date) in `dates`, take the last `value` on or before
    Date (or the nearest one, with direction='nearest')."""
    left = dates.sort_values("Date")
    right = daily[["Ticker", "Date", value]].dropna().sort_values("Date")
    m = pd.merge_asof(left, right.rename(columns={value: out, "Date": f"{out}_date"}),
                      left_on="Date", right_on=f"{out}_date", by="Ticker",
                      tolerance=pd.Timedelta(days=tolerance_days), direction=direction)
    return m


def build_price_frame(tickers: list[str]) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Snapshot price/market cap at each quarter-end and forward returns."""
    prices = load_daily_prices()
    prices = prices[prices.Ticker.isin(tickers)]
    last_date = prices.Date.max()
    qe = quarter_ends(last_date)
    grid = pd.MultiIndex.from_product([qe, tickers], names=["Date", "Ticker"]).to_frame(index=False)

    # Adjusted price at each quarter-end and at each forward horizon
    out = _asof_lookup(prices, grid, "Close", "price")
    out = out.drop(columns="price_date")
    last = prices.groupby("Ticker").Date.max().rename("last_px_date")
    last_px = prices.sort_values("Date").groupby("Ticker").Close.last()
    # A series that ends where its *source* ends (SimFin: Dec 2025) is
    # truncated data, not a delisting. Only earlier endings count as delisted.
    source_end = prices.groupby("Source").Date.max()
    ticker_source = prices.groupby("Ticker").Source.first()
    truncated = last >= ticker_source.map(source_end) - pd.Timedelta(days=10)
    last = last.where(~truncated)  # NaN -> never treated as delisted
    for col, h in HORIZONS.items():
        fut = grid.assign(Date=grid.Date + pd.offsets.QuarterEnd(h))
        f = _asof_lookup(prices, fut, "Close", "p_fut", tolerance_days=10)
        f["Date"] = f["Date"] - pd.offsets.QuarterEnd(h)
        out = out.merge(f[["Date", "Ticker", "p_fut"]], on=["Date", "Ticker"], how="left")
        # Price series that ends inside the horizon (delisting/acquisition):
        # use the last available price, and flag it.
        out = out.merge(last, on="Ticker", how="left")
        horizon_end = out.Date + pd.offsets.QuarterEnd(h)
        ended = out.p_fut.isna() & (out.last_px_date < horizon_end) & (out.last_px_date > out.Date)
        out.loc[ended, "p_fut"] = out.loc[ended, "Ticker"].map(last_px)
        out[col] = out.p_fut / out.price - 1
        out[f"{col}_delisted"] = ended
        # Horizon not yet reached: no target
        out.loc[horizon_end > last_date, col] = np.nan
        out.loc[horizon_end > last_date, f"{col}_delisted"] = False
        out = out.drop(columns=["p_fut", "last_px_date"])

    # Market cap: SimFin Close x Shares Outstanding at the nearest date
    # (SimFin prices cover 2021-01 -> 2025-12), scaled by the adjusted price
    # change between that date and t. Covers dates before and after SimFin's
    # price range and cancels splits, since both are on one basis.
    # Pure price scaling ignores share issuance/buybacks in between: fine for
    # a few quarters, which is all the gap ever is here.
    sp = load_table("shareprices")
    sp = sp[sp.Ticker.isin(tickers)].assign(mcap=lambda d: d["Close"] * d["Shares Outstanding"])
    mc = _asof_lookup(sp, grid, "mcap", "mcap_sf", tolerance_days=400, direction="nearest")
    out = out.merge(mc, on=["Date", "Ticker"], how="left")
    ref = _asof_lookup(prices, mc[["Ticker", "mcap_sf_date"]].dropna()
                       .rename(columns={"mcap_sf_date": "Date"}).drop_duplicates(),
                       "Close", "price_ref")
    out = out.merge(ref[["Ticker", "Date", "price_ref"]]
                    .rename(columns={"Date": "mcap_sf_date"}),
                    on=["Ticker", "mcap_sf_date"], how="left")
    out["market_cap"] = out.mcap_sf * out.price / out.price_ref
    out = out.drop(columns=["mcap_sf", "mcap_sf_date", "price_ref"])
    return out, last_date


# --------------------------------------------------------------------------
# Panel
# --------------------------------------------------------------------------
def build_panel() -> pd.DataFrame:
    fund = build_fundamentals()
    tickers = sorted(fund.Ticker.unique())
    px, last_date = build_price_frame(tickers)

    # Point-in-time join: latest report with publish_date + lag <= quarter-end
    fund = fund.assign(known_from=fund.publish_date + pd.Timedelta(days=PUBLISH_LAG_DAYS))
    fund = fund.dropna(subset=["known_from"]).sort_values("known_from")
    px = px.sort_values("Date")
    panel = pd.merge_asof(px, fund, left_on="Date", right_on="known_from", by="Ticker")
    stale = (panel.Date - panel["Report Date"]).dt.days > MAX_STALENESS_DAYS
    fund_cols = [c for c in fund.columns if c != "Ticker"]
    panel.loc[stale, fund_cols] = np.nan
    panel = panel[panel["Report Date"].notna()]

    # Sector
    comp = load_table("companies")[["Ticker", "Company Name", "IndustryId"]]
    ind = load_table("industries")
    panel = panel.merge(comp, on="Ticker", how="left").merge(ind, on="IndustryId", how="left")
    panel = panel.drop(columns="IndustryId").rename(columns={
        "Company Name": "company", "Industry": "industry", "Sector": "sector",
        "Report Date": "report_date", "Date": "date", "Ticker": "ticker"})

    panel["in_universe"] = (panel.market_cap >= MIN_MARKET_CAP) & \
                           ~panel.sector.isin(EXCLUDED_SECTORS) & panel.price.notna()
    panel = panel.sort_values(["date", "ticker"]).reset_index(drop=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(PANEL_FILE, index=False)
    return panel


def load_panel() -> pd.DataFrame:
    if not PANEL_FILE.exists():
        raise FileNotFoundError(f"{PANEL_FILE} missing. Run: python -m src.panel")
    return pd.read_parquet(PANEL_FILE)


if __name__ == "__main__":
    p = build_panel()
    u = p[p.in_universe]
    print(f"panel: {len(p):,} rows, {p.ticker.nunique()} tickers, {p.shape[1]} columns "
          f"-> {PANEL_FILE.name}")
    print(f"in universe: {len(u):,} rows")
    print(u.groupby("date").agg(n=("ticker", "size"),
                                has_ttm=("inc_revenue_ttm", lambda s: s.notna().sum()),
                                has_fwd_4q=("ret_fwd_4q", lambda s: s.notna().sum()))
          .to_string())

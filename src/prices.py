"""Daily prices for the SimFin universe.

Primary source: yfinance (adjusted close, from 2019 so momentum can be
computed for the first fundamentals, up to today so recent reports get
forward returns). Fallback: SimFin share prices (2021-01 -> 2025-12), used
for tickers yfinance doesn't have, e.g. delisted companies.

Run from the project root:
    python -m src.prices
"""
import time

import pandas as pd
import yfinance as yf

from src.config import PARQUET_DIR
from src.simfin_data import load_table

START = "2019-01-01"
BATCH = 50
BENCHMARKS = ["SPY"]
YF_FILE = PARQUET_DIR / "yf_prices.parquet"


def universe_tickers() -> list[str]:
    """All tickers that have SimFin fundamentals (SimFin spelling)."""
    return sorted(load_table("income").Ticker.unique())


def to_yahoo(ticker: str) -> str | None:
    """SimFin ticker -> Yahoo ticker. None if Yahoo is unlikely to have it."""
    if ticker.endswith("_delisted"):
        return None
    return ticker.replace(".", "-")


def _download_batch(chunk: list[str]) -> pd.DataFrame:
    raw = yf.download(chunk, start=START, auto_adjust=True, progress=False,
                      threads=False, group_by="column")
    if raw.empty:
        return pd.DataFrame(columns=["Date", "Ticker", "Close", "Volume"])
    long = raw[["Close", "Volume"]].stack(level=1, future_stack=True).reset_index()
    long.columns = ["Date", "Ticker", "Close", "Volume"]
    return long.dropna(subset=["Close"])


def download_yfinance(rounds: int = 4, pause: int = 15) -> pd.DataFrame:
    """Incremental: keeps what's already in YF_FILE and only fetches missing
    tickers. Yahoo rate-limits bulk requests, so it retries the missing ones
    for a few rounds with growing pauses. Safe to re-run."""
    mapping = {to_yahoo(t): t for t in universe_tickers() if to_yahoo(t)}
    mapping.update({b: b for b in BENCHMARKS})

    df = pd.read_parquet(YF_FILE) if YF_FILE.exists() else pd.DataFrame()
    have = set(df.Ticker) if len(df) else set()
    todo = [y for y, t in mapping.items() if t not in have]
    PARQUET_DIR.mkdir(parents=True, exist_ok=True)

    for r in range(1, rounds + 1):
        if not todo:
            break
        print(f"round {r}: {len(todo)} tickers to fetch")
        for i in range(0, len(todo), BATCH):
            chunk = todo[i:i + BATCH]
            new = _download_batch(chunk)
            if len(new):
                new["Ticker"] = new["Ticker"].map(mapping)  # back to SimFin spelling
                new["Source"] = "yfinance"
                df = pd.concat([df, new], ignore_index=True)
                df.to_parquet(YF_FILE, index=False)
            print(f"  batch {i // BATCH + 1}: got {new.Ticker.nunique() if len(new) else 0}/{len(chunk)}")
            time.sleep(pause)
        have = set(df.Ticker)
        todo = [y for y in todo if mapping[y] not in have]
        time.sleep(pause * r * 2)

    print(f"yfinance: {df.Ticker.nunique()} of {len(mapping)} tickers, {len(df):,} rows. "
          f"Still missing {len(todo)} (mostly delisted; SimFin prices used instead).")
    return df


def load_daily_prices() -> pd.DataFrame:
    """Long table Date, Ticker, Close (adjusted), Volume, Source.

    yfinance where available; SimFin for tickers yfinance lacks.
    """
    yf_df = pd.read_parquet(YF_FILE)
    sf_df = load_table("shareprices")
    missing = set(universe_tickers()) - set(yf_df.Ticker)
    sf_df = (sf_df[sf_df.Ticker.isin(missing)]
             [["Date", "Ticker", "Adj. Close", "Volume"]]
             .rename(columns={"Adj. Close": "Close"})
             .assign(Source="simfin"))
    return pd.concat([yf_df, sf_df], ignore_index=True).sort_values(["Ticker", "Date"])


if __name__ == "__main__":
    download_yfinance()
    p = load_daily_prices()
    print(p.groupby("Source").Ticker.nunique().to_string())
    n_univ = len(universe_tickers())
    print(f"universe tickers with any prices: {p.Ticker.nunique() - len(BENCHMARKS)} / {n_univ}")

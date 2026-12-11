"""Download SimFin bulk data (US, quarterly) and store it as parquet.

Run from the project root:
    python -m src.simfin_data

SimFin caches its downloads in data/raw/simfin_data and only re-downloads when
the cache is older than REFRESH_DAYS. Cleaned copies are written to
data/raw/parquet, which the rest of the project reads via load_table().
"""
import pandas as pd
import simfin as sf

from src.config import PARQUET_DIR, SIMFIN_DIR, get_key

MARKET = "us"
# SimFin replaces its cache with whatever the free tier serves *today*, and that
# changes over time (the May 2026 snapshot had ~4,000 tickers; Dec 2026 ~1,900).
# Keep this very high so a rerun never silently swaps the dataset. To refresh on
# purpose, back up data/raw first and lower it temporarily.
REFRESH_DAYS = 100_000

# name -> function that loads it from SimFin
_TABLES = {
    "income": lambda: sf.load_income(variant="quarterly", market=MARKET, refresh_days=REFRESH_DAYS),
    "balance": lambda: sf.load_balance(variant="quarterly", market=MARKET, refresh_days=REFRESH_DAYS),
    "cashflow": lambda: sf.load_cashflow(variant="quarterly", market=MARKET, refresh_days=REFRESH_DAYS),
    "shareprices": lambda: sf.load_shareprices(variant="daily", market=MARKET, refresh_days=REFRESH_DAYS),
    "companies": lambda: sf.load_companies(market=MARKET, refresh_days=REFRESH_DAYS),
    "industries": lambda: sf.load_industries(refresh_days=REFRESH_DAYS),
}


def _setup() -> None:
    sf.set_api_key(get_key("SIMFIN_API_KEY"))
    SIMFIN_DIR.mkdir(parents=True, exist_ok=True)
    sf.set_data_dir(str(SIMFIN_DIR))


def _clean_fundamentals(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows that were 'published' before the period ended (data errors)."""
    df = df.reset_index()
    bad = df["Publish Date"] < df["Report Date"]
    if bad.any():
        print(f"  dropping {bad.sum()} rows with Publish Date < Report Date")
    return df[~bad]


def _clean_companies(df: pd.DataFrame) -> pd.DataFrame:
    """Drop entries without a ticker (unlisted SimFin ids, ~40 rows); these
    otherwise show up as duplicate 'None' index labels."""
    df = df.reset_index()
    return df[df["Ticker"].notna()].drop_duplicates("Ticker")


def download_all() -> None:
    _setup()
    PARQUET_DIR.mkdir(parents=True, exist_ok=True)
    for name, load in _TABLES.items():
        print(f"Loading {name} ...")
        df = load()
        if name in ("income", "balance", "cashflow"):
            df = _clean_fundamentals(df)
        elif name == "companies":
            df = _clean_companies(df)
        else:
            df = df.reset_index()
        out = PARQUET_DIR / f"{name}.parquet"
        df.to_parquet(out, index=False)
        print(f"  {len(df):,} rows -> {out.relative_to(PARQUET_DIR.parent.parent.parent)}")


def import_csv_snapshot(csv_dir=None) -> None:
    """Use an older SimFin bulk CSV snapshot (data/us-*-quarterly.csv, from
    ~June 2026: ~3,650 tickers, 2020-07 -> 2025-05) for the fundamentals
    instead of today's smaller free-tier download. Prices, companies and
    industries still come from download_all()."""
    from src.config import DATA_DIR
    csv_dir = csv_dir or DATA_DIR
    PARQUET_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("income", "balance", "cashflow"):
        df = pd.read_csv(csv_dir / f"us-{name}-quarterly.csv", sep=";",
                         parse_dates=["Report Date", "Publish Date", "Restated Date"])
        df = df.set_index(["Ticker", "Report Date"])
        df = _clean_fundamentals(df)
        df.to_parquet(PARQUET_DIR / f"{name}.parquet", index=False)
        print(f"{name}: {len(df):,} rows, {df.Ticker.nunique()} tickers from the CSV snapshot")


def load_table(name: str) -> pd.DataFrame:
    """Read a table saved by download_all()."""
    path = PARQUET_DIR / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing. Run: python -m src.simfin_data")
    return pd.read_parquet(path)


if __name__ == "__main__":
    import sys
    if "--from-csv" in sys.argv:
        import_csv_snapshot()
    else:
        download_all()

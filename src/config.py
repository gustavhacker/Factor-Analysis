"""Project paths and API keys (read from .env)."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
SIMFIN_DIR = RAW_DIR / "simfin_data"   # SimFin's own CSV/zip cache
PARQUET_DIR = RAW_DIR / "parquet"      # our cleaned copies of the raw tables
PROCESSED_DIR = DATA_DIR / "processed" # merged panel, factors, etc.

load_dotenv(ROOT / ".env")


def get_key(name: str) -> str:
    key = os.getenv(name)
    if not key:
        raise RuntimeError(f"{name} is not set. Copy .env.example to .env and fill it in.")
    return key

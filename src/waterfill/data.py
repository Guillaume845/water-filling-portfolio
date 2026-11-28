"""Loading the cached price table (needs pandas)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PRICES = ROOT / "data" / "prices_2015_2020.csv"


def load_prices(start=None, end=None, tickers=None):
    """Daily adjusted closes, rows = days, columns = tickers."""
    import pandas as pd

    df = pd.read_csv(PRICES, index_col=0, parse_dates=True)
    if tickers is not None:
        df = df[list(tickers)]
    return df.loc[start:end]

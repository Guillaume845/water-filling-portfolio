"""Download the daily adjusted closing prices used in the experiments.

The CSV produced here is committed in the repository, so you only need to run
this script if you want to change the universe or the dates.

    python data/download_prices.py
"""
from pathlib import Path

import yfinance as yf

# 25 large US companies that were already listed in 2015, plus AAR Corp (AIR),
# which belongs to the original 4-asset example (NFLX, MSFT, BA, AIR).
TICKERS = [
    "AAPL", "MSFT", "AMZN", "GOOGL", "NVDA", "INTC", "CSCO", "ORCL", "NFLX",
    "JPM", "V", "JNJ", "PFE", "MRK", "UNH", "PG", "KO", "PEP", "WMT", "MCD",
    "HD", "DIS", "XOM", "CVX", "BA", "AIR",
]
START, END = "2015-01-01", "2021-01-01"


def main():
    # A private cache folder avoids sqlite lock errors when several downloads run at once.
    yf.set_tz_cache_location(str(Path(__file__).with_name(".yf_cache")))
    out = Path(__file__).with_name("prices_2015_2020.csv")
    data = yf.download(TICKERS, start=START, end=END, auto_adjust=True,
                       progress=False, threads=False)
    missing = [t for t in TICKERS if data["Close"][t].isna().all()]
    if missing:
        raise RuntimeError(f"download failed for {missing}, try again")
    closes = data["Close"][TICKERS].dropna(how="any")
    closes.round(4).to_csv(out)
    print(f"saved {closes.shape[0]} days x {closes.shape[1]} tickers to {out}")


if __name__ == "__main__":
    main()

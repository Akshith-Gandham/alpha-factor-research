import os
import pandas as pd
import yfinance as yf

# ── Fallback dev universe (18 stocks) ────────────────────────────────────────
TICKERS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "META", "NVDA",
    "JPM", "GS", "BAC", "WFC", "V", "MA",
    "XOM", "CVX",
    "JNJ", "PFE", "MRK", "UNH",
]

SECTOR_MAP = {
    "AAPL": "Information Technology", "MSFT": "Information Technology",
    "GOOGL": "Communication Services", "AMZN": "Consumer Discretionary",
    "META": "Communication Services",  "NVDA": "Information Technology",
    "JPM":  "Financials",              "GS":   "Financials",
    "BAC":  "Financials",              "WFC":  "Financials",
    "V":    "Financials",              "MA":   "Financials",
    "XOM":  "Energy",                  "CVX":  "Energy",
    "JNJ":  "Health Care",             "PFE":  "Health Care",
    "MRK":  "Health Care",             "UNH":  "Health Care",
}

_DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")


def get_sp500_universe():
    import requests
    from io import StringIO

    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    print("Fetching S&P 500 universe from Wikipedia...")
    try:
        resp = requests.get(
            url,
            headers={"User-Agent": "Mozilla/5.0 (compatible; alpha-research-bot/1.0)"},
            timeout=15,
        )
        resp.raise_for_status()
        table = pd.read_html(StringIO(resp.text))[0]
        tickers = (table["Symbol"]
                   .str.replace(".", "-", regex=False)
                   .tolist())
        sector_map = dict(zip(
            table["Symbol"].str.replace(".", "-", regex=False),
            table["GICS Sector"],
        ))
        n_sectors = len(set(sector_map.values()))
        print(f"Got {len(tickers)} tickers across {n_sectors} GICS sectors")
        return tickers, sector_map
    except Exception as exc:
        print(f"Warning: Could not fetch S&P 500 ({exc}). Using 18-stock dev universe.")
        return TICKERS, SECTOR_MAP


def load_price_data(tickers=None, start="2015-01-01", end="2024-12-31",
                    cache_prefix="prices"):
    if tickers is None:
        tickers = TICKERS

    os.makedirs(_DATA_DIR, exist_ok=True)
    close_path  = os.path.join(_DATA_DIR, f"{cache_prefix}_close.parquet")
    volume_path = os.path.join(_DATA_DIR, f"{cache_prefix}_volume.parquet")

    if os.path.exists(close_path) and os.path.exists(volume_path):
        close  = pd.read_parquet(close_path)
        volume = pd.read_parquet(volume_path)
        print(f"Loaded cached data: {len(close)} days x {len(close.columns)} stocks")
    else:
        print(f"Downloading {len(tickers)} tickers from Yahoo Finance "
              f"(first run — may take a few minutes)...")
        chunk_size = 100
        chunks     = [tickers[i:i + chunk_size] for i in range(0, len(tickers), chunk_size)]
        close_frames, vol_frames = [], []

        for i, chunk in enumerate(chunks, 1):
            print(f"  Batch {i}/{len(chunks)} ({len(chunk)} tickers)...")
            try:
                raw = yf.download(chunk, start=start, end=end,
                                  auto_adjust=True, progress=False)
                if isinstance(raw.columns, pd.MultiIndex):
                    close_frames.append(raw["Close"])
                    vol_frames.append(raw["Volume"])
                else:
                    # Single ticker returns flat columns
                    t = chunk[0]
                    close_frames.append(raw[["Close"]].rename(columns={"Close": t}))
                    vol_frames.append(raw[["Volume"]].rename(columns={"Volume": t}))
            except Exception as exc:
                print(f"    Batch {i} failed: {exc}")

        close  = pd.concat(close_frames, axis=1)
        volume = pd.concat(vol_frames,   axis=1)

        # Drop duplicate columns (some tickers may appear twice)
        close  = close.loc[:,  ~close.columns.duplicated()]
        volume = volume.loc[:, ~volume.columns.duplicated()]

        # Keep only stocks with ≥80% data coverage
        valid  = close.isna().mean() < 0.20
        close  = close.loc[:, valid].ffill()
        volume = volume.loc[:, valid].ffill()
        print(f"Kept {valid.sum()}/{len(tickers)} stocks after quality filter")

        close.to_parquet(close_path)
        volume.to_parquet(volume_path)
        print(f"Cached to data/{cache_prefix}_*.parquet")

    returns = close.pct_change()
    return close, volume, returns

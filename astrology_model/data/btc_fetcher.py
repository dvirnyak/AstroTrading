import json
import subprocess
import urllib.parse
import pandas as pd
from astrology_model.config import CACHE_DIR, BTC_KLINES_URL, LIMIT_DAYS

def fetch_json(url: str, params: dict | None = None) -> object:
    if params:
        query = urllib.parse.urlencode(params)
        url = f"{url}?{query}"

    cache_name = url.replace("https://", "").replace("/", "_").replace("?", "_").replace("=", "_").replace("&", "_")
    cache_path = CACHE_DIR / f"{cache_name}.json"
    CACHE_DIR.mkdir(exist_ok=True)

    curl = subprocess.run(
        ["curl", "-fsS", "--max-time", "45", "-o", str(cache_path), url],
        capture_output=True,
        text=True,
    )
    if curl.returncode != 0:
        if cache_path.exists() and cache_path.stat().st_size > 0:
            return json.loads(cache_path.read_text())
        raise RuntimeError(f"Failed to fetch {url}: {curl.stderr.strip()}")

    return json.loads(cache_path.read_text())


def fetch_btc_data() -> pd.DataFrame:
    """Fetch daily Bitcoin price data from Binance."""
    print(f"Fetching {LIMIT_DAYS} days of daily BTCUSDT data...")
    klines = fetch_json(BTC_KLINES_URL, {"symbol": "BTCUSDT", "interval": "1d", "limit": LIMIT_DAYS})
    
    df = pd.DataFrame(klines, columns=[
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_asset_volume", "number_of_trades",
        "taker_buy_base_asset_volume", "taker_buy_quote_asset_volume", "ignore"
    ])
    
    df["date"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df["close"] = df["close"].astype(float)
    df["open"] = df["open"].astype(float)
    df["high"] = df["high"].astype(float)
    df["low"] = df["low"].astype(float)
    df["return"] = df["close"].pct_change()
    df["target"] = (df["return"].shift(-1) > 0).astype(int)  # 1 if next day is UP, else 0
    
    return df.dropna().reset_index(drop=True)

import json
import subprocess
import urllib.parse
from dataclasses import dataclass
from datetime import datetime, timezone
import numpy as np
from options_viz.config import CACHE_DIR, OPTIONS_INFO_URL, OPTIONS_MARK_URL, SPOT_URL

@dataclass
class MarketData:
    option_symbols: list[dict]
    marks: dict[str, dict]


@dataclass
class OptionExpiry:
    expiry_ms: int
    expiry_date: datetime
    days_ahead: float
    target_days: int
    chain: list[dict]
    spot: float
    probabilities: dict[str, np.ndarray]


def fetch_json(url: str, params: dict | None = None) -> object:
    if params:
        query = urllib.parse.urlencode(params)
        url = f"{url}?{query}"

    cache_name = url.replace("https://", "").replace("/", "_").replace("?", "_")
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


def fetch_market_data() -> MarketData:
    info = fetch_json(OPTIONS_INFO_URL)
    marks = {m["symbol"]: m for m in fetch_json(OPTIONS_MARK_URL)}
    symbols = info.get("optionSymbols", info.get("symbols", []))
    return MarketData(option_symbols=symbols, marks=marks)


def fetch_spot_history(days: int) -> tuple[list[datetime], np.ndarray]:
    candles = fetch_json(
        SPOT_URL,
        {
            "symbol": "BTCUSDT",
            "interval": "1d",
            "limit": days,
        },
    )
    dates = [datetime.fromtimestamp(c[0] / 1000, tz=timezone.utc) for c in candles]
    closes = np.array([float(c[4]) for c in candles])
    return dates, closes


def fetch_current_spot() -> float:
    candles = fetch_json(
        SPOT_URL,
        {
            "symbol": "BTCUSDT",
            "interval": "1m",
            "limit": 1,
        },
    )
    return float(candles[-1][4])


def fetch_option_chain(market: MarketData, expiry_ms: int) -> list[dict]:
    chain: list[dict] = []
    for symbol in market.option_symbols:
        if (
            symbol.get("underlying") != "BTCUSDT"
            or symbol.get("side") != "CALL"
            or symbol.get("status") != "TRADING"
            or symbol.get("expiryDate") != expiry_ms
        ):
            continue

        mark = market.marks.get(symbol["symbol"])
        if mark is None:
            continue

        chain.append(
            {
                "strike": float(symbol["strikePrice"]),
                "price": float(mark["markPrice"]),
                "iv": float(mark["markIV"]),
                "delta": float(mark["delta"]),
                "r": float(mark["riskFreeInterest"]),
            }
        )

    return sorted(chain, key=lambda row: row["strike"])


def pick_nearest_expiry(market: MarketData, target_days: int) -> tuple[int, datetime, float]:
    now = datetime.now(timezone.utc)

    expiries = sorted(
        {
            s["expiryDate"]
            for s in market.option_symbols
            if s.get("underlying") == "BTCUSDT" and s.get("side") == "CALL"
        }
    )

    best_ms = min(
        expiries,
        key=lambda expiry_ms: abs(
            (datetime.fromtimestamp(expiry_ms / 1000, tz=timezone.utc) - now).days
            - target_days
        ),
    )
    expiry_date = datetime.fromtimestamp(best_ms / 1000, tz=timezone.utc)
    days_ahead = (expiry_date - now).total_seconds() / 86400
    return best_ms, expiry_date, days_ahead

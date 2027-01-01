from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

UNIVERSE_FILE = DATA_DIR / "universe.json"

S1_FILE = DATA_DIR / "strategy1_8ema_pullback.json"
S2_FILE = DATA_DIR / "strategy2_support_breakout.json"
S3_FILE = DATA_DIR / "strategy3_consolidation_box.json"
S4_FILE = DATA_DIR / "strategy4_channel_breakout.json"

SGT = ZoneInfo("Asia/Singapore")


def load_universe() -> dict[str, dict]:
    if not UNIVERSE_FILE.exists():
        raise FileNotFoundError(f"Missing {UNIVERSE_FILE}. Run universe.py first.")
    payload = json.loads(UNIVERSE_FILE.read_text(encoding="utf-8"))
    records = payload.get("records", [])
    if records:
        return {
            r["symbol"].strip().upper(): {
                "market_cap": float(r.get("market_cap", 0.0)),
                "dollar_vol": float(r.get("avg_vol_20d", 0.0)) * float(r.get("last_close", 0.0)),
            }
            for r in records
            if isinstance(r.get("symbol"), str)
        }
    tickers = payload.get("tickers", payload.get("symbols", []))
    return {t.strip().upper(): {"market_cap": 0.0, "dollar_vol": 0.0} for t in tickers if isinstance(t, str)}


def format_market_cap(meta: dict) -> str:
    """Display-only market cap label."""
    if "mkt_cap_m" in meta and meta["mkt_cap_m"]:
        mcap_m = float(meta["mkt_cap_m"])
        return f"${mcap_m / 1000:.2f}B" if mcap_m >= 1000 else f"${mcap_m:.0f}M"
    mcap = meta.get("market_cap", 0.0)
    if mcap >= 10_000_000_000:
        return f"${mcap / 1e9:.0f}B"
    if mcap > 0:
        return f"${mcap / 1e9:.1f}B"
    return "N/A"


def prepare_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["ema8"] = out["Close"].ewm(span=8, adjust=False).mean()
    out["sma50"] = out["Close"].rolling(50).mean()
    out["sma200"] = out["Close"].rolling(200).mean()
    out["vol20"] = out["Volume"].rolling(20).mean()
    out["prev_close"] = out["Close"].shift(1)
    out["gap_pct"] = (out["Open"] - out["prev_close"]) / out["prev_close"] * 100.0
    out["bar_range_pct"] = (out["High"] - out["Low"]) / out["Close"] * 100.0

    # Passive ATR(14) for post-entry volatility drift tracking
    tr = pd.concat(
        [
            out["High"] - out["Low"],
            (out["High"] - out["prev_close"]).abs(),
            (out["Low"] - out["prev_close"]).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["atr14"] = tr.rolling(14).mean()

    # MACD(12, 26, 9) histogram for Strategy 4 momentum turn check
    ema12 = out["Close"].ewm(span=12, adjust=False).mean()
    ema26 = out["Close"].ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    macd_signal = macd_line.ewm(span=9, adjust=False).mean()
    out["macd_hist"] = macd_line - macd_signal
    return out


def check_strategy1_8ema_pullback(df: pd.DataFrame, meta: dict) -> dict | None:
    """1. Uptrend (50>200SMA) + recent 5d >=2% gap-up or steady rise pulling back to 8EMA."""
    if len(df) < 210:
        return None
    d = prepare_indicators(df)
    last = d.iloc[-1]
    if pd.isna(last["sma200"]):
        return None

    if not (last["sma50"] > last["sma200"] and last["Close"] > last["sma50"] and last["ema8"] > last["sma50"]):
        return None

    recent = d.iloc[-6:-1]
    max_gap_5d = float(recent["gap_pct"].max())
    run_15d_pct = (
        (float(recent["High"].max()) - float(d["Close"].iloc[-16]))
        / float(d["Close"].iloc[-16])
        * 100.0
    )

    gap_days = recent[recent["gap_pct"] >= 2.0]
    if not gap_days.empty:
        latest_gap_low = float(gap_days.iloc[-1]["Low"])
        if last["Close"] < latest_gap_low:
            return None

    sma50_rising = float(last["sma50"]) > float(d["sma50"].iloc[-15])
    if max_gap_5d < 2.0 and not (sma50_rising and run_15d_pct >= 4.0):
        return None

    dist_ema8_pct = (float(last["Close"]) - float(last["ema8"])) / float(last["ema8"]) * 100.0
    if -0.4 <= dist_ema8_pct <= 1.0:
        return {
            "close": round(float(last["Close"]), 2),
            "mcap": format_market_cap(meta),
            "ema8_level": round(float(last["ema8"]), 2),
            "dist_to_8ema_pct": round(dist_ema8_pct, 2),
            "run_15d_pct": round(run_15d_pct, 1),
        }
    return None


def check_strategy2_support_breakout(df: pd.DataFrame, meta: dict) -> dict | None:
    """2. Uptrend Double-Bottom / Support Shelf Launch: 2+ floor touches -> green launch with upside room."""
    if len(df) < 210:
        return None
    d = prepare_indicators(df)
    last = d.iloc[-1]
    prev = d.iloc[-2]
    if pd.isna(last["sma50"]) or pd.isna(last["sma200"]):
        return None

    close_val = float(last["Close"])
    sma50_val = float(last["sma50"])
    sma200_val = float(last["sma200"])

    if not (sma50_val > sma200_val and close_val > sma200_val):
        return None

    window = d.iloc[-45:]
    lows = window["Low"].to_numpy()
    closes = window["Close"].to_numpy()

    floor_anchor = float(np.percentile(lows, 12))
    touches = np.where((lows >= floor_anchor * 0.975) & (lows <= floor_anchor * 1.025))[0]
    if len(touches) < 2 or (touches[-1] - touches[0]) < 4:
        return None

    undercut_closes = int(np.sum(closes < floor_anchor * 0.97))
    if undercut_closes > 1:
        return None

    bars_since_last_touch = (len(window) - 1) - int(touches[-1])
    if not (1 <= bars_since_last_touch <= 5):
        return None

    swing_high = float(window["High"].max())
    upside_to_res_pct = (swing_high - close_val) / close_val * 100.0
    bounce_from_floor_pct = (close_val - floor_anchor) / floor_anchor * 100.0

    if upside_to_res_pct < 8.0 or bounce_from_floor_pct < 1.5:
        return None
    if upside_to_res_pct < bounce_from_floor_pct * 0.9:
        return None

    bar_range = float(last["High"] - last["Low"])
    close_pos = ((close_val - float(last["Low"])) / bar_range) if bar_range > 0 else 0.5
    green_launch = (
        close_val > float(last["Open"])
        and close_val > float(prev["Close"])
        and close_pos >= 0.55
    )

    if green_launch:
        return {
            "close": round(close_val, 2),
            "mcap": format_market_cap(meta),
            "support_floor": round(floor_anchor, 2),
            "swing_high_target": round(swing_high, 2),
            "upside_pct": round(upside_to_res_pct, 1),
            "bounce_pct": round(bounce_from_floor_pct, 1),
            "bars_since_touch": int(bars_since_last_touch),
            "reclaimed_50sma": bool(close_val >= sma50_val),
        }
    return None


def _find_swing_points(values: np.ndarray, order: int = 1) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
    """Return (swing_highs, swing_lows) as (index, price) pairs."""
    swing_highs: list[tuple[int, float]] = []
    swing_lows: list[tuple[int, float]] = []
    n = len(values)
    for i in range(order, n - order):
        window = values[i - order : i + order + 1]
        val = float(values[i])
        if val == float(np.max(window)):
            swing_highs.append((i, val))
        if val == float(np.min(window)):
            swing_lows.append((i, val))
    return swing_highs, swing_lows


def check_strategy3_consolidation_box(df: pd.DataFrame, meta: dict) -> dict | None:
    """
    3. Pre-Breakout Bullish Box (Box Theory - Long Only):
       - Primary uptrend (Close > 50SMA > 200SMA) + active mover (ADR20 >= 2.0%)
       - Prior >= 4% climb into a 7-26 day horizontal rectangle (2.5% to 8.0% height)
       - True box oscillation: >= 2 spaced ceiling touches, >= 2 spaced floor touches,
         >= 45% of closes in upper half (blocks V-dips), and higher/equal second half low
       - Coiling BEFORE breakout: today's close sits between -4.5% and +0.5% of Box Top
    """
    if len(df) < 210:
        return None
    d = prepare_indicators(df)
    last = d.iloc[-1]
    prev = d.iloc[-2]
    if pd.isna(last["sma50"]) or pd.isna(last["sma200"]):
        return None

    close_val = float(last["Close"])
    sma50_val = float(last["sma50"])
    sma200_val = float(last["sma200"])

    # 1. Long-only primary uptrend alignment
    if not (sma50_val > sma200_val and close_val > sma50_val):
        return None

    # 2. Active mover filter (filters out slow staples like CL; favors 2%+ daily movers)
    adr20 = float(d["bar_range_pct"].iloc[-20:].mean())
    if adr20 < 2.0:
        return None

    best_box: tuple[float, dict] | None = None

    for box_len in range(7, 27):
        box = d.iloc[-(box_len + 1) : -1].reset_index(drop=True)
        highs = box["High"].to_numpy(dtype=float)
        lows = box["Low"].to_numpy(dtype=float)
        closes = box["Close"].to_numpy(dtype=float)

        box_high = float(np.max(highs))
        box_low = float(np.min(lows))
        box_span = box_high - box_low
        if box_span <= 0:
            continue

        box_width_pct = box_span / max(box_low, 1e-6) * 100.0
        if not (2.5 <= box_width_pct <= 8.0):
            continue

        # 3. Prior >= 4% climb into the box from below (bullish continuation)
        pre_box = d.iloc[-(box_len + 31) : -(box_len + 1)]
        if len(pre_box) < 10:
            continue
        pre_low = float(pre_box["Low"].min())
        if pre_low >= box_low * 0.995:
            continue
        prior_rally_pct = (box_high - pre_low) / max(pre_low, 1e-6) * 100.0
        if prior_rally_pct < 4.0:
            continue

        # 4. Anti-V-dip check: >= 45% of closes in upper half & second half holds higher/equal low
        box_mid = (box_high + box_low) / 2.0
        if np.mean(closes >= box_mid) < 0.45:
            continue

        half_idx = len(box) // 2
        if float(np.min(lows[half_idx:])) < float(np.min(lows[:half_idx])) * 0.992:
            continue

        # 5. Horizontal Box Top & Box Bottom touches spaced apart
        top_hits = np.where(highs >= box_high - 0.25 * box_span)[0]
        bot_hits = np.where(lows <= box_low + 0.30 * box_span)[0]
        if len(top_hits) < 2 or (top_hits[-1] - top_hits[0]) < 4:
            continue
        if len(bot_hits) < 2 or (bot_hits[-1] - bot_hits[0]) < 3:
            continue

        # 6. Pre-breakout coil: upper 45% of box (-4.5% to +0.5% relative to Box Top)
        dist_to_top_pct = (close_val - box_high) / box_high * 100.0
        pos_in_box = (close_val - box_low) / box_span
        curling_up = close_val >= float(last["Open"]) or close_val > float(prev["Close"])

        if (
            -4.5 <= dist_to_top_pct <= 0.5
            and pos_in_box >= 0.55
            and curling_up
            and float(last["Low"]) >= box_low * 0.985
        ):
            metrics = {
                "close": round(close_val, 2),
                "mcap": format_market_cap(meta),
                "box_high": round(box_high, 2),
                "box_low": round(box_low, 2),
                "dist_to_top_pct": round(dist_to_top_pct, 2),
                "box_width_pct": round(box_width_pct, 2),
                "box_days": box_len,
            }
            if best_box is None or box_width_pct < best_box[0]:
                best_box = (box_width_pct, metrics)

    return best_box[1] if best_box else None

def check_strategy4_channel_breakout(df: pd.DataFrame, meta: dict) -> dict | None:
    """4. Descending Channel / Falling Wedge Watch: sharp selloff holding lower support & testing upper line."""
    if len(df) < 50:
        return None
    d = prepare_indicators(df)
    last = d.iloc[-1]
    prev = d.iloc[-2]

    close_val = float(last["Close"])
    if close_val <= 0:
        return None

    if not (close_val > float(last["Open"]) or close_val > float(prev["Close"])):
        return None

    macd_hist = float(last["macd_hist"])
    prev_macd_hist = float(prev["macd_hist"])
    if pd.isna(macd_hist) or pd.isna(prev_macd_hist) or macd_hist <= prev_macd_hist:
        return None

    sma200 = float(last["sma200"]) if not pd.isna(last["sma200"]) else np.nan
    if not np.isnan(sma200) and close_val < sma200:
        room_to_200 = (sma200 - close_val) / close_val * 100.0
        if room_to_200 < 5.0:
            return None

    best_setup: tuple[float, dict] | None = None

    for ch_len in (10, 14, 18):
        ch = d.iloc[-(ch_len + 1) : -1].reset_index(drop=True)
        if len(ch) < 10:
            continue

        highs = ch["High"].to_numpy(dtype=float)
        lows = ch["Low"].to_numpy(dtype=float)
        closes = ch["Close"].to_numpy(dtype=float)

        swing_highs, _ = _find_swing_points(highs, order=1)
        _, swing_lows = _find_swing_points(lows, order=1)

        if len(swing_highs) < 2:
            mid = len(highs) // 2
            swing_highs = [
                (int(np.argmax(highs[:mid])), float(np.max(highs[:mid]))),
                (mid + int(np.argmax(highs[mid:])), float(np.max(highs[mid:]))),
            ]
        if len(swing_lows) < 2:
            mid = len(lows) // 2
            swing_lows = [
                (int(np.argmin(lows[:mid])), float(np.min(lows[:mid]))),
                (mid + int(np.argmin(lows[mid:])), float(np.min(lows[mid:]))),
            ]

        (x1_h, y1_h), (x2_h, y2_h) = swing_highs[-2], swing_highs[-1]
        (x1_l, y1_l), (x2_l, y2_l) = swing_lows[-2], swing_lows[-1]

        if x2_h <= x1_h or x2_l <= x1_l:
            continue

        upper_slope = (y2_h - y1_h) / (x2_h - x1_h)
        lower_slope = (y2_l - y1_l) / (x2_l - x1_l)

        if upper_slope >= 0 or lower_slope >= 0:
            continue

        x_idx = np.arange(len(ch), dtype=float)
        lower_line = y1_l + lower_slope * (x_idx - x1_l)
        if np.any(closes < lower_line * 0.985):
            continue

        upper_today = y2_h + upper_slope * (len(ch) - x2_h)
        lower_today = y2_l + lower_slope * (len(ch) - x2_l)
        if upper_today <= 0 or upper_today <= lower_today:
            continue

        if close_val < lower_today * 0.985 or float(last["Low"]) < lower_today * 0.985:
            continue

        prior_high = float(d["High"].iloc[-(ch_len + 25) : -1].max())
        pullback_pct = (prior_high - float(np.min(lows))) / max(prior_high, 1e-6) * 100.0
        if pullback_pct < 18.0:
            continue

        breakout_pct = (close_val - upper_today) / upper_today * 100.0
        if -1.5 <= breakout_pct <= 2.0:
            channel_width_pct = (upper_today - lower_today) / max(lower_today, 1e-6) * 100.0
            metrics = {
                "close": round(close_val, 2),
                "mcap": format_market_cap(meta),
                "trendline_start": round(float(y1_h), 2),
                "trendline_level": round(upper_today, 2),
                "breakout_pct": round(breakout_pct, 2),
                "channel_days": ch_len,
                "pullback_pct": round(pullback_pct, 2),
            }
            score = abs(breakout_pct) + channel_width_pct * 0.25
            if best_setup is None or score < best_setup[0]:
                best_setup = (score, metrics)

    return best_setup[1] if best_setup else None


def save_results(file_path: Path, strategy_name: str, matches: list[dict], sort_az: bool = True) -> None:
    if sort_az:
        matches.sort(key=lambda item: item["symbol"])
    payload = {
        "strategy": strategy_name,
        "generated_at_sgt": datetime.now(SGT).strftime("%Y-%m-%d %H:%M:%S SGT"),
        "count": len(matches),
        "matches": matches,
    }
    file_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def run_scan() -> None:
    universe_map = load_universe()
    tickers = sorted(universe_map.keys())
    print(f"[scanner] Scanning {len(tickers)} tickers across Strategies 1-4 (sorted A-Z)...")

    s1_matches: list[dict] = []
    s2_matches: list[dict] = []
    s3_matches: list[dict] = []
    s4_matches: list[dict] = []

    chunk_size = 100
    for i in range(0, len(tickers), chunk_size):
        batch = tickers[i : i + chunk_size]
        raw = yf.download(
            tickers=batch,
            period="1y",
            interval="1d",
            group_by="ticker",
            auto_adjust=True,
            threads=True,
            progress=False,
        )
        if raw.empty:
            continue

        for sym in batch:
            if isinstance(raw.columns, pd.MultiIndex):
                if sym not in raw.columns.get_level_values(0):
                    continue
                df = raw[sym].dropna(subset=["Open", "High", "Low", "Close", "Volume"])
            else:
                df = raw.dropna(subset=["Open", "High", "Low", "Close", "Volume"])

            if df.empty:
                continue

            as_of = str(df.index[-1])[:10]
            meta = universe_map.get(sym, {})

            for strat_idx, (fn, bucket) in enumerate(
                [
                    (check_strategy1_8ema_pullback, s1_matches),
                    (check_strategy2_support_breakout, s2_matches),
                    (check_strategy3_consolidation_box, s3_matches),
                    (check_strategy4_channel_breakout, s4_matches),
                ],
                start=1,
            ):
                try:
                    res = fn(df, meta)
                    if res:
                        bucket.append({"symbol": sym, "as_of": as_of, "metrics": res})
                except Exception as exc:
                    print(f"[warn] S{strat_idx} error scanning {sym}: {exc}")

    save_results(S1_FILE, "Strategy 1: Uptrend 8EMA Pullback", s1_matches)
    save_results(S2_FILE, "Strategy 2: Double Bottom Launch", s2_matches)
    save_results(S3_FILE, "Strategy 3: Pre-Breakout Consolidation Box", s3_matches)
    save_results(S4_FILE, "Strategy 4: Descending Trend Breakout", s4_matches)

    print(
        f"[scanner] Done. S1 (8EMA): {len(s1_matches)} | "
        f"S2 (Double Bottom): {len(s2_matches)} | "
        f"S3 (Pre-Breakout Box): {len(s3_matches)} | "
        f"S4 (Trend Breakout): {len(s4_matches)}"
    )


if __name__ == "__main__":
    run_scan()

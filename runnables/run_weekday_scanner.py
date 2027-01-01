from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

import econ_calendar
import universe
import universe2

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
UNIVERSE_FILE = DATA_DIR / "universe.json"
UNIVERSE2_FILE = DATA_DIR / "universe2_s5.json"

SGT = ZoneInfo("Asia/Singapore")


def send_telegram(text: str) -> None:
    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        raise RuntimeError("Missing TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID environment variables.")

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    resp = requests.post(
        url,
        json={
            "chat_id": chat_id,
            "text": text,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        },
        timeout=20,
    )
    resp.raise_for_status()


def _count_records(path: Path) -> int:
    if not path.exists():
        return 0
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return len(payload)
    records = payload.get("records", payload.get("tickers", payload.get("symbols", [])))
    return len(records)


def main() -> None:
    parser = argparse.ArgumentParser(description="Refresh stock universes and weekly econ calendar.")
    parser.add_argument(
        "--target",
        choices=["both", "core", "s5"],
        default="both",
        help="Which universe to refresh (default: both)",
    )
    args = parser.parse_args()

    now_sgt = datetime.now(SGT).strftime("%a %d %b %Y, %I:%M %p SGT")
    print(f"[sunday_job] Starting universe refresh (target={args.target}) at {now_sgt}...")

    # 1. Refresh core universe.json (/s1-/s4)
    if args.target in ("both", "core"):
        if hasattr(universe, "build_universe"):
            universe.build_universe()
        elif hasattr(universe, "main"):
            universe.main()
        else:
            raise AttributeError("universe.py must expose build_universe() or main().")

    # 2. Refresh small-cap universe2_s5.json (/s5)
    if args.target in ("both", "s5"):
        if hasattr(universe2, "get_universe2"):
            universe2.get_universe2(force_refresh=True)
        elif hasattr(universe2, "main"):
            universe2.main()
        else:
            raise AttributeError("universe2.py must expose get_universe2() or main().")

    # 3. Refresh weekly US economic calendar
    cal_payload = econ_calendar.build_weekly_econ_calendar()
    week_events = cal_payload.get("week_event_count", 0)

    # 4. Read updated counts from both files
    core_count = _count_records(UNIVERSE_FILE)
    s5_count = _count_records(UNIVERSE2_FILE)

    core_tag = "Updated" if args.target in ("both", "core") else "Cached"
    s5_tag = "Updated" if args.target in ("both", "s5") else "Cached"

    msg = (
        f"🔄 <b>Universe &amp; Econ Refresh Complete</b>\n"
        f"<i>{now_sgt} | Mode: {args.target.upper()}</i>\n\n"
        f"• <b>Core Universe (/s1–/s4):</b> {core_tag} (<b>{core_count} stocks</b>)\n"
        f"• <b>/s5 Small-Cap Universe:</b> {s5_tag} (<b>{s5_count} stocks</b>)\n"
        f"• <b>Weekly US Econ Events Loaded:</b> {week_events} High/Med releases\n"
        f"• <b>Next Scan:</b> Monday 11:00 PM SGT"
    )
    send_telegram(msg)
    print("[sunday_job] Combined Telegram notification sent.")


if __name__ == "__main__":
    main()

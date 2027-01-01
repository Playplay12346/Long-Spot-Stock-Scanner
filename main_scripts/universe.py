from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CALENDAR_FILE = DATA_DIR / "econ_calendar.json"

CALENDAR_JSON_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"

SGT = ZoneInfo("Asia/Singapore")
ET = ZoneInfo("America/New_York")

TARGET_COUNTRY = "USD"
# Include both High (red) and Medium (orange) USD releases so active days don't show blank
ALLOWED_IMPACTS = {"High", "Medium"}


def build_weekly_econ_calendar() -> dict:
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
    }
    resp = requests.get(CALENDAR_JSON_URL, headers=headers, timeout=15)
    resp.raise_for_status()
    raw_events = resp.json()

    now_sgt = datetime.now(SGT)
    weekly_events: list[dict] = []

    for item in raw_events:
        if item.get("country") != TARGET_COUNTRY:
            continue
        if item.get("impact") not in ALLOWED_IMPACTS:
            continue

        raw_date = item.get("date", "")
        if not raw_date:
            continue

        try:
            dt_et = datetime.fromisoformat(raw_date)
            dt_sgt = dt_et.astimezone(SGT)
        except ValueError:
            continue

        weekly_events.append(
            {
                "title": item.get("title", "Unknown Event"),
                "impact": item.get("impact", ""),
                "iso_sgt": dt_sgt.isoformat(),
                "date_sgt_key": dt_sgt.strftime("%Y-%m-%d"),
                "day_label_sgt": dt_sgt.strftime("%a %d %b"),
                "time_sgt": dt_sgt.strftime("%I:%M %p SGT"),
                "time_et": dt_et.strftime("%I:%M %p ET"),
                "forecast": item.get("forecast") or "-",
                "previous": item.get("previous") or "-",
            }
        )

    weekly_events.sort(key=lambda e: e["iso_sgt"])

    payload = {
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "updated_at_sgt": now_sgt.strftime("%Y-%m-%d %H:%M SGT"),
        "week_event_count": len(weekly_events),
        "events": weekly_events,
    }

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CALENDAR_FILE.write_text(json.dumps(payload, indent=2))
    print(f"[done] Saved {len(weekly_events)} weekly USD events -> {CALENDAR_FILE.name}")
    return payload


if __name__ == "__main__":
    build_weekly_econ_calendar()

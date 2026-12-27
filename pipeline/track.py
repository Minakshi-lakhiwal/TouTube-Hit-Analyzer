"""Growth tracking: save current view counts of every collected video.

Each run adds one snapshot. Comparing snapshots shows which videos are growing now.
Costs about 1 quota unit per 50 videos, so it can run many times a day.
"""
import datetime as dt
import json
import os
import sys

from dotenv import load_dotenv

from collect import ApiError, fetch_all, write_jsonl
from config import RAW, ROOT


def main():
    load_dotenv(ROOT / ".env")
    key = os.environ.get("YOUTUBE_API_KEY", "").strip()
    files = sorted(RAW.glob("run_date=*/videos.jsonl"))
    if not key or not files:
        sys.exit("Run the collect step first (it needs an API key in .env).")
    ids = sorted({json.loads(x)["id"] for f in files for x in open(f, encoding="utf-8")})
    now = dt.datetime.now(dt.timezone.utc).replace(microsecond=0)
    try:
        items = fetch_all("videos", ids, key, "statistics")
    except ApiError as e:
        sys.exit(f"YouTube rejected the request: {e}")
    folder = RAW / "snapshots"
    folder.mkdir(exist_ok=True)
    write_jsonl(folder / f"{now:%Y-%m-%dT%H%M%SZ}.jsonl",
                [{"video_id": i["id"], "observed_at": now.isoformat(),
                  "views": int(i["statistics"].get("viewCount", 0))} for i in items])
    print(f"Snapshot of {len(items)} videos saved at {now:%H:%M} UTC "
          f"({len(list(folder.glob('*.jsonl')))} snapshots so far)")


if __name__ == "__main__":
    main()

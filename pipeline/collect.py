"""Stage 1 + 2: collect from the YouTube Data API v3 and store the untouched JSON.

search.list   -> which videos to study (category x length x publication window)
videos.list   -> statistics, duration, tags
channels.list -> subscriber counts and creator country

Every search response is cached, so an interrupted run continues where it stopped.
"""
import datetime as dt
import itertools
import json
import os
import sys
import time

import requests
from dotenv import load_dotenv

from config import CATEGORIES, LENGTHS, RAW, ROOT, WINDOWS

API = "https://www.googleapis.com/youtube/v3/"


class ApiError(Exception):
    def __init__(self, status, reason, message):
        super().__init__(f"{status} {reason}: {message}")
        self.reason = reason


def call(endpoint, key, **params):
    # The key travels in a header so it can never show up in a logged URL.
    for attempt in range(4):
        try:
            r = requests.get(API + endpoint, params=params, timeout=30,
                             headers={"X-Goog-Api-Key": key})
        except (requests.ConnectionError, requests.Timeout):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
            continue
        if r.ok:
            return r.json()
        if r.status_code >= 500 and attempt < 3:
            time.sleep(2 ** attempt)
            continue
        try:
            err = r.json()["error"]
            reason = (err.get("errors") or [{}])[0].get("reason", "unknown")
            message = err.get("message", "")
        except (ValueError, KeyError):
            reason, message = "unknown", r.text[:200]
        raise ApiError(r.status_code, reason, message)


def write_jsonl(path, rows):
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def current_run():
    """Reuse the newest unfinished run, otherwise start one for today."""
    today = dt.datetime.now(dt.timezone.utc).date().isoformat()
    runs = sorted(RAW.glob("run_date=*"))
    if runs and not (runs[-1] / "manifest.json").exists():
        return runs[-1]
    run = RAW / f"run_date={today}"
    if (run / "manifest.json").exists():
        print(f"Today's collection is already complete: {run}")
        return None
    (run / "search_cache").mkdir(parents=True, exist_ok=True)
    return run


def search(run, key):
    base = dt.datetime.fromisoformat(run.name.split("=")[1]).replace(tzinfo=dt.timezone.utc)
    stamp = lambda days: (base - dt.timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")
    hits, skipped, calls = [], [], 0
    for cat, name in CATEGORIES.items():
        for length, (w, (start, end)) in itertools.product(LENGTHS, enumerate(WINDOWS)):
            cache = run / "search_cache" / f"{cat}_{length}_{w}.json"
            if cache.exists():
                page = json.loads(cache.read_text(encoding="utf-8"))
            else:
                try:
                    page = call("search", key, part="snippet", type="video", maxResults=50,
                                order="viewCount", videoCategoryId=cat, videoDuration=length,
                                publishedAfter=stamp(start), publishedBefore=stamp(end))
                except ApiError as e:
                    if e.reason in ("quotaExceeded", "rateLimitExceeded", "dailyLimitExceeded"):
                        sys.exit(f"Daily search quota reached after {calls} calls. Progress is "
                                 "saved: run the same command after midnight Pacific Time.")
                    if e.reason in ("invalidVideoCategoryId", "videoCategoryNotFound", "notFound"):
                        skipped.append(f"{cat}/{length}/{w}: {e}")
                        continue
                    sys.exit(f"YouTube rejected the request: {e}")
                calls += 1
                cache.write_text(json.dumps(page, ensure_ascii=False), encoding="utf-8")
            for rank, item in enumerate(page.get("items", []), 1):
                hits.append({"search_category_id": cat, "length": length, "window": w, "rank": rank,
                             "video_id": item["id"]["videoId"]})
        print(f"  {name}: {len(hits)} search hits so far")
    return hits, skipped


def fetch_all(endpoint, ids, key, part):
    rows = []
    for i in range(0, len(ids), 50):
        rows += call(endpoint, key, part=part, id=",".join(ids[i:i + 50]),
                     maxResults=50).get("items", [])
    return rows


def main():
    load_dotenv(ROOT / ".env")
    key = os.environ.get("YOUTUBE_API_KEY", "").strip()
    if not key:
        sys.exit("No API key. Copy .env.example to .env and paste your key into it.")
    run = current_run()
    if run is None:
        return
    print(f"Collecting into {run}")
    try:
        hits, skipped = search(run, key)
        write_jsonl(run / "search.jsonl", hits)
        videos = fetch_all("videos", sorted({h["video_id"] for h in hits}), key,
                           "snippet,contentDetails,statistics,status")
        write_jsonl(run / "videos.jsonl", videos)
        channels = fetch_all("channels", sorted({v["snippet"]["channelId"] for v in videos}), key,
                             "snippet,statistics")
        write_jsonl(run / "channels.jsonl", channels)
    except ApiError as e:
        sys.exit(f"YouTube rejected the request: {e}")
    manifest = {"collected_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                "synthetic": False, "search_hits": len(hits), "videos": len(videos),
                "channels": len(channels), "skipped_searches": skipped}
    (run / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

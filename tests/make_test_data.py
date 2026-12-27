"""Writes INVENTED data in the YouTube API's response shape, only to test the code.

It goes to data_test/, never data/, and the dashboard shows a warning banner for it.
"""
import datetime as dt
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
from config import CATEGORIES, RAW  # noqa: E402

random.seed(1)
now = dt.datetime.now(dt.timezone.utc)
run = RAW / f"run_date={now.date()}"
run.mkdir(parents=True, exist_ok=True)

channels = [{"id": f"C{i}", "snippet": {"title": f"Test channel {i}",
             **({} if i % 9 == 0 else {"country": random.choice(["US", "IN", "BR", "JP", "GB", "FR"])})},
             "statistics": {"subscriberCount": str(int(10 ** random.uniform(3, 7.6))),
                            "hiddenSubscriberCount": i % 50 == 0, "videoCount": "10"}}
            for i in range(700)]
videos, hits = [], []
for i in range(2500):
    ch, cat = random.choice(channels), random.choice(list(CATEGORIES))
    subs = int(ch["statistics"]["subscriberCount"])
    secs = random.choice([random.randint(10, 180), random.randint(181, 5000)])
    views = int(subs ** 0.7 * 10 ** random.gauss(1.2, 0.5)) + 1
    stats = {"viewCount": str(views), "likeCount": str(int(views * random.uniform(.005, .08))),
             "commentCount": str(int(views * random.uniform(0, .006)))}
    if i % 40 == 0:
        del stats["likeCount"]
    dur = "P0D" if i % 100 == 0 else f"PT{secs // 3600}H{secs % 3600 // 60}M{secs % 60}S"
    videos.append({"id": f"V{i}", "snippet": {
        "publishedAt": (now - dt.timedelta(minutes=random.randint(7 * 1440, 97 * 1440))
                        ).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "channelId": ch["id"], "channelTitle": ch["snippet"]["title"],
        "title": f"Test video {i}" + random.choice(["", "?", " long title" * 3]),
        "description": "x" * random.randint(0, 900), "tags": ["t"] * random.randint(0, 20),
        "categoryId": cat, "liveBroadcastContent": "none"},
        "contentDetails": {"duration": dur, "definition": "hd", "caption": "false"},
        "statistics": stats, "status": {"madeForKids": False}})
    for _ in range(random.choice([1, 1, 2])):
        hits.append({"search_category_id": cat, "window": 0,
                     "rank": random.randint(1, 50), "video_id": f"V{i}"})
for name, rows in (("search", hits), ("videos", videos), ("channels", channels)):
    with open(run / f"{name}.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
(run / "manifest.json").write_text(json.dumps(
    {"collected_at": now.isoformat(timespec="seconds"), "synthetic": True,
     "search_hits": len(hits), "videos": len(videos), "channels": len(channels),
     "skipped_searches": []}))
words = ["I love this!", "Terrible, waste of time", "What song is this?", "Muito bom \u2764", "\U0001F602\U0001F602"]
with open(run / "comments.jsonl", "w", encoding="utf-8") as f:
    for v in videos[:60]:
        f.write(json.dumps({"video_id": v["id"], "status": "ok", "comments": [
            {"text": random.choice(words), "likes": 1, "published_at": None} for _ in range(12)]}) + "\n")
(RAW / "snapshots").mkdir(exist_ok=True)
later = now + dt.timedelta(hours=5)
with open(RAW / "snapshots" / "test.jsonl", "w", encoding="utf-8") as f:
    for v in videos:
        f.write(json.dumps({"video_id": v["id"], "observed_at": later.isoformat(),
                            "views": int(v["statistics"]["viewCount"]) + 500}) + "\n")
print("Test data written to", run)

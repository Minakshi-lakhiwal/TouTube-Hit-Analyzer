"""Stage 1b: up to 100 top comments per video. Costs 1 quota unit per video, no searches.

Only the text, like count and date are requested. Author names are never collected.
One JSON line per video, appended as it arrives, so an interrupted run continues.
"""
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

from dotenv import load_dotenv

from collect import ApiError, call
from config import RAW, ROOT

FIELDS = "items(snippet(topLevelComment(snippet(textOriginal,likeCount,publishedAt))))"


def fetch(video_id, key):
    try:
        page = call("commentThreads", key, part="snippet", videoId=video_id, maxResults=100,
                    order="relevance", textFormat="plainText", fields=FIELDS)
    except ApiError as e:
        if e.reason in ("commentsDisabled", "videoNotFound", "forbidden", "processingFailure"):
            return {"video_id": video_id, "status": e.reason, "comments": []}
        raise
    found = [i["snippet"]["topLevelComment"]["snippet"] for i in page.get("items", [])]
    return {"video_id": video_id, "status": "ok", "comments": [
        {"text": c.get("textOriginal", ""), "likes": c.get("likeCount", 0),
         "published_at": c.get("publishedAt")} for c in found]}


def main():
    load_dotenv(ROOT / ".env")
    key = os.environ.get("YOUTUBE_API_KEY", "").strip()
    runs = sorted(p.parent for p in RAW.glob("run_date=*/manifest.json"))
    if not key or not runs:
        sys.exit("Run the collect step first (it needs an API key in .env).")
    out = runs[-1] / "comments.jsonl"
    done = set()
    if out.exists():
        lines = out.read_text(encoding="utf-8").split("\n")
        good = [x for x in lines if x.endswith("]}")]  # drops a line cut off by a crash
        done = {json.loads(x)["video_id"] for x in good}
        out.write_text("".join(x + "\n" for x in good), encoding="utf-8")
    videos = [json.loads(x)["id"] for x in open(runs[-1] / "videos.jsonl", encoding="utf-8")]
    todo = [v for v in dict.fromkeys(videos) if v not in done]
    print(f"Comments: {len(done)} videos already done, {len(todo)} to fetch")
    total = 0
    with ThreadPoolExecutor(8) as pool, open(out, "a", encoding="utf-8") as f:
        try:
            for n, row in enumerate(pool.map(lambda v: fetch(v, key), todo), 1):
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                total += len(row["comments"])
                if n % 500 == 0:
                    print(f"  {n} videos, {total:,} comments")
        except ApiError as e:
            pool.shutdown(cancel_futures=True)
            sys.exit(f"Stopped: {e}. Progress is saved; run the same command again later.")
    print(f"Added {total:,} comments from {len(todo)} videos")


if __name__ == "__main__":
    main()

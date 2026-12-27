"""Settings shared by every pipeline stage."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / os.environ.get("DATA_DIR", "data")
RAW, SILVER, GOLD = DATA / "raw", DATA / "silver", DATA / "gold"

# Creator countries shown by name. The rest are grouped as "Other countries".
COUNTRIES = {"US": "United States", "IN": "India", "BR": "Brazil", "JP": "Japan",
             "GB": "United Kingdom", "KR": "South Korea"}
OTHER, UNKNOWN = "Other countries", "Not stated"
CATEGORIES = {
    "10": "Music", "17": "Sports", "20": "Gaming", "22": "People & Blogs",
    "24": "Entertainment", "25": "News & Politics", "26": "Howto & Style",
    "27": "Education", "28": "Science & Tech",
}
# Publication windows in days before the run. Videos younger than a week are
# skipped because their view counts are still climbing quickly.
WINDOWS = [(37, 7), (67, 37), (97, 67)]
# YouTube's own length filters: under 4 min, 4-20 min, over 20 min. Without them
# about 85% of the most-viewed results are short videos, too few long ones to compare.
# (Slicing by regionCode was tried first: any two regions shared 58-81% of videos.)
LENGTHS = ["short", "medium", "long"]
# 9 categories x 3 lengths x 3 windows = 81 searches (YouTube allows 100 a day).

"""Opens the dashboard headlessly, changes every filter, and fails on any exception."""
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
v = pd.read_parquet(ROOT / "data_test/silver/videos")
assert v.video_id.is_unique, "duplicate video"
assert (v.views > 0).all() and (v.duration_sec > 0).all()
r = v.dropna(subset=["engagement_rate"]).iloc[0]
assert abs(r.engagement_rate - (r.likes + r.comments) / r.views * 100) < 1e-9
known = v.country != "Not stated"
assert v.weekday[known].notna().all() and v.weekday[~known].isna().all()
assert v.daypart[~known].isna().all(), "unknown time was given a label"
br = v[v.country == "Brazil"]
local = br.published_utc.dt.tz_localize("UTC").dt.tz_convert("America/Sao_Paulo")
assert (local.dt.hour == br.publish_hour).all(), "local publish hour is wrong"
assert (local.dt.strftime("%a") == br.weekday).all(), "local weekday is wrong"
c = pd.read_parquet(ROOT / "data_test/gold/correlations").set_index(["target", "feature"])
expected = v[["log_subs", "views"]].corr("spearman").iloc[0, 1]
assert abs(c.loc[("Views", "Channel subscribers"), "spearman"] - expected) < 1e-6, "Spearman mismatch"

app = AppTest.from_file(str(ROOT / "dashboard/app.py"), default_timeout=60).run()
assert not app.exception, app.exception
for key, value in (("country", ["India"]), ("category", ["Music"]), ("format", "Short (3 min or less)")):
    w = app.multiselect(key=key) if isinstance(value, list) else app.selectbox(key=key)
    w.set_value(value).run()
    assert not app.exception, (key, app.exception)
print("All checks passed.")

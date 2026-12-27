"""Stage 4: interactive dashboard over the Parquet tables written by Spark."""
import html
import json
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
from config import GOLD, OTHER, SILVER, UNKNOWN  # noqa: E402

PAGE, CARD, LINE, TEXT, MUTED = "#12122b", "#1d1e40", "#363860", "#f0effa", "#b3b2cf"
VIOLET, AQUA, CORAL, GREY = "#8f7bf2", "#12a594", "#ec5f6b", "#565a8a"
RAMP = ["#2b2b5c", "#483f94", "#6a57c9", "#8f7bf2", "#c4b8ff"]
DURATIONS = ["0-1 min", "1-3 min", "3-10 min", "10-20 min", "20-60 min", "60+ min"]
TIERS = ["<100K", "100K-1M", "1M-10M", "10M+"]
DAYPARTS = ["Night 0-6", "Morning 6-12", "Afternoon 12-18", "Evening 18-24"]
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
SHORT, LONG = "Short (3 min or less)", "Long (over 3 min)"
FORMATS = {SHORT: VIOLET, LONG: AQUA}
MOODS = {"positive": AQUA, "neutral": GREY, "negative": CORAL}
MIN_N = 10  # groups smaller than this are hidden: their medians are noise
METRICS = {  # label -> (column, number format, suffix)
    "Engagement": ("engagement_rate", ".2f", "%"),
    "Views": ("views", ".3s", ""),
    "Views per day": ("views_per_day", ".3s", ""),
    "Comments": ("comment_rate", ".3f", "%"),
}

st.set_page_config(page_title="YouTube Hit Analyzer", page_icon=":material/play_circle:", layout="wide")
st.html(f"""<style>
.block-container {{padding-top: 1.6rem; max-width: 1440px}}
[data-testid="stSidebar"] {{background: {CARD}; border-right: 1px solid {LINE}}}
[class*="st-key-card"] {{background: {CARD}; border: 1px solid {LINE}; border-radius: 18px; padding: 1.15rem 1.3rem}}
[class*="st-key-card"] h3 {{font-size: 1.12rem; font-weight: 700; padding: 0 0 .35rem}}
.hero {{background: linear-gradient(110deg, #4b35b8 0%, #7a4fd6 55%, #a35fd0 100%); border-radius: 22px;
  padding: 1.5rem 1.8rem; display: flex; flex-wrap: wrap; gap: 1.2rem 2.6rem; align-items: center; color: #fff}}
.hero h1 {{font-size: 1.9rem; font-weight: 800; margin: 0; padding: 0; flex: 1 1 320px; color: #fff; line-height: 1.2}}
.hero div b {{display: block; font-size: 1.65rem; font-weight: 800; line-height: 1.15}}
.hero div span {{font-size: .84rem; color: #ece6ff}}
.find {{color: {TEXT}; font-size: .97rem; line-height: 1.45}} .find b {{color: #c4b8ff}}
.grid {{display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: 14px; padding-bottom: .4rem}}
.grid a {{color: {TEXT}; text-decoration: none; background: {PAGE}; border: 1px solid {LINE}; border-radius: 14px;
  overflow: hidden; display: block; transition: border-color .15s}}
.grid a:hover, .grid a:focus-visible {{border-color: {VIOLET}}}
.grid img {{width: 100%; aspect-ratio: 16/9; object-fit: cover; display: block; border-radius: 0; background: {LINE}}}
.grid div {{padding: .6rem .75rem .7rem}}
.grid p {{margin: 0; font-size: .86rem; line-height: 1.35; height: 2.7em; overflow: hidden; font-weight: 600}}
.grid small {{color: {MUTED}; display: block; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; margin-top: .3rem}}
.grid strong {{color: #c4b8ff; font-size: .95rem}}
.flow {{display: flex; gap: .6rem; align-items: stretch; flex-wrap: wrap}}
.flow > div {{flex: 1 1 190px; background: {PAGE}; border: 1px solid {LINE}; border-radius: 16px; padding: 1.1rem 1.2rem}}
.flow > i {{align-self: center; color: {VIOLET}; font-size: 1.7rem; font-style: normal}}
.flow h4 {{margin: 0 0 .1rem; padding: 0; font-size: 1.05rem}} .flow em {{font-style: normal; color: {MUTED}; font-size: .87rem}}
.flow b {{display: block; font-size: 1.7rem; font-weight: 800; margin-top: .75rem; line-height: 1.15; color: #c4b8ff}}
.pick span {{color: {MUTED}; font-size: .9rem}} .pick b {{display: block; font-size: 1.8rem; line-height: 1.3; font-weight: 800; color: #c4b8ff}}
.chips span {{display: inline-block; background: {PAGE}; border: 1px solid {LINE}; border-radius: 99px;
  padding: .3rem .85rem; margin: 0 .45rem .5rem 0; font-size: .9rem}}
</style>""")


@st.cache_data
def load(stamp):
    gold = {n: pd.read_parquet(GOLD / n) for n in
            ("correlations", "model_metrics", "importance", "holdout", "scenarios", "growth", "emoji")}
    videos = pd.read_parquet(SILVER / "videos").merge(
        gold["growth"][["video_id", "gained", "per_hour"]], on="video_id", how="left")
    return videos, gold


def style(fig, height=360, x=None, y=None, legend=False):
    fig.update_layout(
        height=height, margin=dict(l=8, r=30, t=34 if legend else 8, b=8),
        paper_bgcolor=CARD, plot_bgcolor=CARD, showlegend=legend, bargap=0.38,
        font=dict(family="Plus Jakarta Sans, Segoe UI, sans-serif", size=13, color=TEXT),
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, traceorder="normal"),
        hoverlabel=dict(bgcolor=PAGE, bordercolor=LINE, font=dict(color=TEXT, size=13)))
    axis = dict(gridcolor=LINE, zeroline=False, automargin=True, title_font=dict(color=MUTED, size=12), ticks="")
    fig.update_xaxes(title=x, **axis)
    fig.update_yaxes(title=y, **axis)
    return fig


def bare(fig, height):
    """Horizontal bars that carry their own labels need no axis or grid."""
    style(fig, height)
    fig.update_xaxes(showticklabels=False, showgrid=False)
    fig.update_yaxes(showgrid=False)
    return fig


def show(fig, key, **kw):
    return st.plotly_chart(fig, key=key, theme=None, width="stretch", config={"displayModeBar": False}, **kw)


def card(name, title=None):
    box = st.container(key=f"card_{name}", height="stretch")
    if title:
        box.subheader(title, anchor=False)
    return box


def finding(text):
    st.html(f'<div class="find">{text}</div>')


def compact(n):
    for size, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(n) >= size:
            return f"{n / size:.1f}{suffix}"
    return f"{n:,.0f}"


def number(v, spec, suffix):
    return compact(v) if spec.endswith("s") else f"{v:{spec}}{suffix}"


def grouped(df, by, col):
    g = df.dropna(subset=[col]).groupby(by, observed=True)[col].agg(["median", "size"]).reset_index()
    return g[g["size"] >= MIN_N]


def gallery(df, label):
    """Video cards. Titles come from YouTube users, so they are escaped."""
    cards = "".join(
        f'<a href="https://www.youtube.com/watch?v={html.escape(r.video_id)}" target="_blank" rel="noopener">'
        f'<img src="https://i.ytimg.com/vi/{html.escape(r.video_id)}/mqdefault.jpg" alt="" loading="lazy">'
        f"<div><p>{html.escape(r.title)}</p><small>{html.escape(r.channel or '')}</small>"
        f"<strong>{label(r)}</strong></div></a>" for r in df.itertuples())
    st.markdown(f'<div class="grid">{cards}</div>', unsafe_allow_html=True)


def heat(g, x, y, xs, ys, key):
    z = g.pivot(index=y, columns=x, values="median").reindex(index=ys, columns=xs)
    n = g.pivot(index=y, columns=x, values="size").reindex(index=ys, columns=xs)
    fig = go.Figure(go.Heatmap(
        z=z.values, x=xs, y=ys, customdata=n.values, colorscale=RAMP, xgap=4, ygap=4, showscale=False,
        text=[["" if pd.isna(v) else f"{v:.1f}%" for v in row] for row in z.values],
        hoverongaps=False, texttemplate="%{text}",
        hovertemplate="%{y}, %{x}<br><b>%{z:.2f}%</b> engagement<br>%{customdata} videos<extra></extra>"))
    style(fig, 40 + 40 * len(ys))
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=False, autorange="reversed")
    show(fig, key)


info_path = GOLD / "run_info.json"
if not info_path.exists():
    st.title("YouTube Hit Analyzer")
    st.info("No processed data yet. Run the collect and process steps first (see README.md).")
    st.stop()
info = json.loads(info_path.read_text(encoding="utf-8"))
rows, gold = load(info_path.stat().st_mtime)
quality, mood = dict(info["quality"]), info["mood"]
order = [c for c in sorted(rows.country.unique()) if c not in (OTHER, UNKNOWN)] + [OTHER, UNKNOWN]

with st.sidebar:
    st.header("Filters", anchor=False)
    countries = st.multiselect("Creator country", order, key="country", placeholder="All")
    cats = st.multiselect("Category", sorted(rows.category.unique()), key="category", placeholder="All")
    fmt = st.selectbox("Length", ["All", *FORMATS], key="format")
    lo, hi = rows.published_date.min(), rows.published_date.max()
    dates = st.date_input("Published", (lo, hi), min_value=lo, max_value=hi, key="dates")

d = rows
if countries:
    d = d[d.country.isin(countries)]
if cats:
    d = d[d.category.isin(cats)]
if fmt != "All":
    d = d[d.format == fmt]
if len(dates) == 2:
    d = d[(d.published_date >= dates[0]) & (d.published_date <= dates[1])]
if d.empty:
    st.warning("No videos match these filters.")
    st.stop()

st.html('<div class="hero"><h1>What makes a YouTube video a hit?</h1>' + "".join(
    f"<div><b>{value}</b><span>{label}</span></div>" for value, label in [
        (f"{len(d):,}", "popular videos"), (compact(d.views.sum()), "total views"),
        (compact(d.scored.sum()), "comments read by AI"), ("n/a" if d.engagement_rate.isna().all() else f"{d.engagement_rate.median():.2f}%", "typical engagement")
    ]) + "</div>")
if info["synthetic"]:
    st.error("TEST DATA: these numbers are invented to test the software. Do not report them.",
             icon=":material/warning:")

tabs = st.tabs([":material/account_tree: Pipeline", ":material/bar_chart: Descriptive", ":material/mood: Viewer mood",
                ":material/search_insights: Diagnostic", ":material/trending_up: Predictive",
                ":material/lightbulb: Prescriptive"])

with tabs[0], card("pipeline", "From YouTube to insight"):
    arrow = "<i>&#10140;</i>"
    st.html('<div class="flow">' + arrow.join(
        f"<div><h4>{name}</h4><em>{tool}</em><b>{a}</b><em>{al}</em><b>{b}</b><em>{bl}</em></div>"
        for name, tool, a, al, b, bl in [
            ("1. Collect", "YouTube API", f"{quality['Unique video records returned']:,}", "videos",
             f"{mood['comments']:,}", "comments"),
            ("2. Store", "Data lake (JSON, Parquet)", f"{info['raw_mb']:.0f} MB", "raw data",
             f"{info['snapshots']}", "live view snapshot" + ("" if info["snapshots"] == 1 else "s")),
            ("3. Process", "Apache Spark + AI", f"{quality['Unique videos analysed']:,}", "clean videos",
             f"{sum(mood['scored'].values()):,}", "comments scored for mood"),
            ("4. Visualize", "Streamlit + Plotly", "4", "levels of analytics", "Live", "filters and drill-down")]
    ) + "</div>")

with tabs[1]:
    left, right = st.columns([5, 7])
    with left, card("bars", "Which category wins?"):
        metric = st.segmented_control("Compare by", list(METRICS), default="Engagement", key="metric",
                                      label_visibility="collapsed") or "Engagement"
        col, spec, suffix = METRICS[metric]
        g = grouped(d, "category", col).sort_values("median")
        chosen = None
        if g.empty:
            st.info("Too few videos.")
        else:
            finding(f"<b>{g.iloc[-1].category}</b> leads. Click a bar to see its videos.")
            fig = go.Figure(go.Bar(
                x=g["median"], y=g.category, orientation="h", customdata=g["size"],
                marker=dict(color=VIOLET, cornerradius=6), text=[number(v, spec, suffix) for v in g["median"]],
                textposition="outside", cliponaxis=False,
                hovertemplate="<b>%{y}</b><br>%{text}<br>%{customdata} videos<extra></extra>"))
            picked = show(bare(fig, 30 + 38 * len(g)), "bars", on_select="rerun", selection_mode="points")
            points = picked["selection"]["points"] if picked else []
            chosen = points[0]["y"] if points else None
    with right, card("top", f"Top videos: {chosen}" if chosen else "Top videos"):
        pool = d[d.category == chosen] if chosen else d
        lists = {
            "Most viewed": (pool, "views", lambda r: compact(r.views) + " views"),
            "Most engaging": (pool, "engagement_rate", lambda r: f"{r.engagement_rate:.1f}% engagement"),
            "Beat their size": (pool[pool.subscribers >= 1000].assign(ratio=lambda x: x.views / x.subscribers),
                                "ratio", lambda r: f"{compact(r.ratio)}x their subscribers")}
        if pool.per_hour.gt(0).sum() >= 6:
            lists["Rising now"] = (pool, "per_hour", lambda r: f"+{compact(r.per_hour)} views/hour")
        pick = st.segmented_control("Show", list(lists), default="Most viewed", key="top_list",
                                    label_visibility="collapsed") or "Most viewed"
        source, by, label = lists.get(pick, lists["Most viewed"])
        gallery(source.dropna(subset=[by]).nlargest(6, by), label)

    left, right = st.columns(2)
    with left, card("map", "Where do hits come from?"):
        g = d.dropna(subset=["country_iso3"]).groupby(["country_iso3", "country_name"]).agg(
            n=("video_id", "size"), eng=("engagement_rate", "median")).reset_index()
        if len(g):
            t = g.loc[g.n.idxmax()]
            finding(f"<b>{t.country_name}</b> made the most: {t.n} videos.")
            fig = go.Figure(go.Choropleth(
                locations=g.country_iso3, z=g.n, colorscale=RAMP, showscale=False, zmin=0,
                marker=dict(line=dict(color=CARD, width=0.6)), customdata=g[["country_name", "eng"]],
                hovertemplate="<b>%{customdata[0]}</b><br>%{z} videos<br>%{customdata[1]:.2f}% engagement<extra></extra>"))
            style(fig, 260)
            fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), geo=dict(
                bgcolor=CARD, landcolor="#282a52", showland=True, showframe=False, showcoastlines=False,
                showcountries=False, showlakes=False, projection_type="equirectangular", lataxis_range=[-56, 78]))
            show(fig, "map")
    with right, card("timing", "When are engaging videos published?"):
        g = grouped(d, ["weekday", "daypart"], "engagement_rate")
        if g.empty:
            st.info("Too few videos.")
        else:
            t = g.loc[g["median"].idxmax()]
            finding(f"<b>{t.weekday} {t.daypart.split()[0].lower()}</b> stands out at {t['median']:.1f}% "
                    f"({t['size']} videos, creator's local time).")
            heat(g, "weekday", "daypart", DAYS, DAYPARTS, "timing")

with tabs[2]:
    s = d[d.scored.fillna(0) > 0]
    if s.scored.sum() < 100:
        st.info("Too few comments for these filters.")
    else:
        left, right = st.columns([7, 5])
        with left, card("mood", "How do viewers feel?"):
            g = s.groupby("category")[["positive", "negative", "scored"]].sum()
            g = g[g.scored >= 100]
            g["neutral"] = g.scored - g.positive - g.negative
            share = g[list(MOODS)].div(g.scored, axis=0).mul(100).sort_values("positive")
            finding(f"<b>{share.index[-1]}</b> gets the happiest comments, <b>{share.negative.idxmax()}</b> the most negative.")
            fig = go.Figure([go.Bar(
                name=m.capitalize(), y=share.index, x=share[m], orientation="h",
                marker=dict(color=c, line=dict(color=CARD, width=2)), text=share[m], texttemplate="%{text:.0f}%",
                textposition="inside", insidetextanchor="middle", textfont=dict(color="#ffffff"),
                hovertemplate="<b>%{y}</b><br>%{x:.0f}% " + m + "<extra></extra>") for m, c in MOODS.items()])
            style(fig, 90 + 42 * len(share), legend=True)
            fig.update_layout(barmode="stack")
            fig.update_xaxes(showticklabels=False, showgrid=False)
            fig.update_yaxes(showgrid=False)
            show(fig, "mood")
        with right, card("emoji", "Favourite reactions"):
            e = gold["emoji"]
            e = e[e.video_id.isin(d.video_id)].groupby("emoji").comments.sum().nlargest(10).iloc[::-1]
            fig = go.Figure(go.Bar(
                x=e.values, y=e.index, orientation="h", marker=dict(color=VIOLET, cornerradius=6),
                text=[f"{v:,}" for v in e.values], textposition="outside", cliponaxis=False,
                hovertemplate="%{y} in %{x:,} comments<extra></extra>"))
            bare(fig, 470)
            fig.update_yaxes(tickfont_size=20)
            show(fig, "emoji")
        with card("loved", "Strongest reactions"):
            side = st.segmented_control("Show", ["Happiest", "Most negative"], default="Happiest", key="side",
                                        label_visibility="collapsed") or "Happiest"
            col = "positive_share" if side == "Happiest" else "negative_share"
            gallery(s[s.scored >= 20].nlargest(6, [col, "views"]),
                    lambda r: f"{getattr(r, col):.0f}% {col.split('_')[0]} comments")

with tabs[3]:
    with card("why", "Is it the category, or the length?"):
        g = grouped(d, ["category", "duration_bucket"], "engagement_rate")
        p = g.pivot(index="category", columns="duration_bucket", values="median")
        if {"0-1 min", "1-3 min"} <= set(p.columns) and len(p[["0-1 min", "1-3 min"]].dropna()):
            pair = p[["0-1 min", "1-3 min"]].dropna()
            wins = int((pair["1-3 min"] > pair["0-1 min"]).sum())
            finding(f"In <b>{wins} of {len(pair)}</b> categories, 1-3 minute videos engage more than those under a minute.")
        if g.empty:
            st.info("Too few videos.")
        else:
            heat(g, "duration_bucket", "category", DURATIONS, sorted(g.category.unique()), "why")
    a, b, c = st.columns(3)
    with a, card("happy", "Do happy comments mean more likes?"):
        bands = ["0-20", "20-40", "40-60", "60-80", "80-100"]
        m = d.dropna(subset=["positive_share"])
        m = m.assign(band=pd.cut(m.positive_share, [-1, 20, 40, 60, 80, 100], labels=bands))
        g = grouped(m, "band", "like_rate")
        if len(g) > 1:
            up = g["median"].iloc[-1] / g["median"].iloc[0]
            middle = g["median"].iloc[1:-1].min() if len(g) > 2 else None
            ends = min(g["median"].iloc[0], g["median"].iloc[-1])
            if up > 1.25:
                finding(f"<b>Yes.</b> The happiest group gets {up:.1f}x the likes of the least happy.")
            elif up < 0.8:
                finding(f"<b>No.</b> The happiest group gets only {up:.1f}x the likes of the least happy.")
            elif middle is not None and middle < 0.8 * ends:
                finding("<b>Not by itself.</b> Both extremes get more likes than the middle.")
            else:
                finding("<b>No clear link.</b>")
        fig = go.Figure(go.Bar(
            x=g.band.astype(str), y=g["median"], customdata=g["size"], marker=dict(color=AQUA, cornerradius=6),
            text=[f"{v:.1f}%" for v in g["median"]], textposition="outside", cliponaxis=False,
            hovertemplate="%{x}% positive comments<br><b>%{y:.2f}%</b> like rate<br>%{customdata} videos<extra></extra>"))
        style(fig, 330, "% of comments that are positive")
        fig.update_xaxes(type="category", tickangle=0)
        fig.update_xaxes(showgrid=False)
        fig.update_yaxes(showticklabels=False, showgrid=False)
        show(fig, "happy")
    with b, card("tiers", "Does channel size matter?"):
        g = grouped(d, ["channel_tier", "format"], "engagement_rate")
        fig = go.Figure()
        for f, color in FORMATS.items():
            q = g[g.format == f].set_index("channel_tier").reindex(TIERS)
            if q["median"].notna().any():
                fig.add_scatter(x=TIERS, y=q["median"], name=f.split()[0], mode="lines+markers", customdata=q["size"],
                                line=dict(color=color, width=3), marker=dict(size=10),
                                hovertemplate="<b>%{x} subscribers</b><br>%{y:.2f}% engagement<br>"
                                              "%{customdata} videos<extra></extra>")
        style(fig, 370, "Subscribers", "Engagement", legend=True)
        fig.update_xaxes(showgrid=False)
        fig.update_yaxes(rangemode="tozero", ticksuffix="%")
        show(fig, "tiers")
    with c, card("corr", "What goes with engagement?"):
        q = gold["correlations"].query("target == 'Engagement rate'").dropna()
        q = q.reindex(q.spearman.abs().nlargest(7).index[::-1])
        words = lambda v: ("Strong" if abs(v) >= .5 else "Moderate" if abs(v) >= .3 else "Weak") + (
            " rise" if v > 0 else " fall")
        fig = go.Figure(go.Bar(
            x=q.spearman, y=q.feature, orientation="h", customdata=[words(v) for v in q.spearman],
            marker=dict(color=[AQUA if v > 0 else CORAL for v in q.spearman], cornerradius=6),
            hovertemplate="<b>%{y}</b><br>%{customdata}<extra></extra>"))
        bare(fig, 340)
        reach = q.spearman.abs().max() * 1.1
        fig.update_xaxes(range=[-reach, reach], zeroline=True, zerolinecolor=MUTED)
        show(fig, "corr")
        st.html(f'<div class="find"><span style="color:{AQUA}">&#9632;</span> goes with more &nbsp; '
                f'<span style="color:{CORAL}">&#9632;</span> goes with less</div>')

with tabs[4]:
    rising = d[d.per_hour > 0].nlargest(8, "per_hour").iloc[::-1]
    if len(rising) >= 5:
        with card("rising", "Growing fastest right now"):
            t = rising.iloc[-1]
            finding(f"The leader gains <b>{compact(t.per_hour)} views an hour</b>.")
            names = [x if len(x) <= 58 else x[:56] + "…" for x in rising.title]
            fig = go.Figure(go.Bar(
                x=rising.per_hour, y=list(range(len(rising))), orientation="h", customdata=rising[["channel", "category"]],
                marker=dict(color=AQUA, cornerradius=6), text=[f"+{compact(v)}/hour" for v in rising.per_hour],
                textposition="outside", cliponaxis=False,
                hovertemplate="%{customdata[0]}<br>%{customdata[1]}<br><b>%{text}</b><extra></extra>"))
            bare(fig, 50 + 40 * len(rising))
            fig.update_yaxes(tickvals=list(range(len(rising))), ticktext=[html.escape(n) for n in names])
            fig.update_layout(margin_r=90)
            show(fig, "rising")
    left, right = st.columns([7, 5])
    with left, card("fit", "Can we predict views before publishing?"):
        best = gold["model_metrics"].query("chosen").iloc[0]
        finding(f"Half of the predictions land within <b>{best.typical_error_factor:.1f}x</b> of the real views.")
        h = gold["holdout"]
        ends = [min(h.views.min(), h.predicted_views.min()), max(h.views.max(), h.predicted_views.max())]
        fig = go.Figure(go.Scatter(
            x=h.predicted_views, y=h.views, mode="markers",
            customdata=[(html.escape(t[:70]), html.escape(c or "")) for t, c in zip(h.title, h.channel)],
            marker=dict(color=VIOLET, size=9, opacity=0.65, line=dict(color=CARD, width=1)),
            hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}<br>Predicted %{x:.3s}"
                          "<br>Actual %{y:.3s}<extra></extra>"))
        fig.add_scatter(x=ends, y=ends, mode="lines", line=dict(color=MUTED, width=1.5), hoverinfo="skip")
        style(fig, 400, "Predicted views", "Actual views")
        fig.update_xaxes(type="log", dtick=1)
        fig.update_yaxes(type="log", dtick=1)
        show(fig, "fit")
    with right, card("imp", "What decides the prediction?"):
        i = gold["importance"].nlargest(6, "rmse_increase").iloc[::-1]
        finding(f"<b>{i.feature.iloc[-1]}</b> matters most.")
        fig = go.Figure(go.Bar(x=i.rmse_increase.clip(lower=0), y=i.feature, orientation="h",
                               marker=dict(color=VIOLET, cornerradius=6),
                               hovertemplate="<b>%{y}</b><extra></extra>"))
        show(bare(fig, 400), "imp")

with tabs[5]:
    s = gold["scenarios"]
    with card("choose", "Plan your next video"):
        a, b, c = st.columns(3)
        cat = a.selectbox("Category", sorted(s.category.unique()), key="p_cat")
        home = [x for x in order if x in set(s.country)]
        mkt = b.selectbox("Country", home, index=home.index("India") if "India" in home else 0, key="p_mkt")
        sizes = [t for t in TIERS if t in set(s.channel_tier)]
        tier = c.selectbox("Subscribers", sizes, key="p_tier")
    s = s[(s.category == cat) & (s.country == mkt) & (s.channel_tier == tier)]
    ok = s[s.similar_videos >= MIN_N]
    if ok.empty:
        st.warning("Too few similar videos to advise. Try another channel size.")
    else:
        plan = ok.loc[ok.groupby("duration_bucket").predicted_views.idxmax()].sort_values("predicted_views")
        best = plan.iloc[-1]
        loved = plan.loc[plan.observed_engagement.idxmax()] if plan.observed_engagement.notna().any() else best
        times = ok[ok.duration_bucket == best.duration_bucket].predicted_views
        when = (f"{'Weekend' if best.is_weekend else 'Weekday'} {best.daypart.split()[0].lower()}"
                if times.max() / times.min() > 1.1 else "Any time")  # under 10% apart = no real winner
        for box, (key, label, value) in zip(st.columns(3), [
                ("p1", "Best length for reach", best.duration_bucket),
                ("p2", "Best length for likes and comments", loved.duration_bucket),
                ("p3", "Best time to publish", when)]):
            with box, card(key):
                st.html(f'<div class="pick"><span>{label}</span><b>{value}</b></div>')
        left, right = st.columns([7, 5])
        with left, card("options", "Views by length, if it becomes a hit"):
            lengths = [x for x in reversed(DURATIONS) if x in set(plan.duration_bucket)]
            p = plan.set_index("duration_bucket").loc[lengths]
            fig = go.Figure()
            fig.add_bar(x=p.high - p.low, base=p.low, y=lengths, orientation="h", width=0.28, hoverinfo="skip",
                        marker=dict(color="#483f94", cornerradius=8))
            fig.add_scatter(x=p.predicted_views, y=lengths, mode="markers+text", marker=dict(color="#c4b8ff", size=16),
                            text=[compact(v) for v in p.predicted_views], textposition="top center",
                            customdata=[(compact(a), compact(b)) for a, b in zip(p.low, p.high)],
                            hovertemplate="<b>%{y}</b><br>%{text} views<br>Range %{customdata[0]} to %{customdata[1]}"
                                          "<extra></extra>")
            style(fig, 130 + 62 * len(lengths))
            fig.update_xaxes(tickformat="~s", rangemode="tozero")
            fig.update_yaxes(showgrid=False, range=[-0.6, len(lengths) - 0.3])
            show(fig, "options")
        with right, card("tags", f"Tags that hits in {cat} use"):
            t = rows[rows.category == cat][["channel_id", "tags"]].explode("tags").dropna()
            t["tags"] = t.tags.str.lower().str.strip("# ")
            t = t[t.tags.str.len().between(3, 28)].groupby("tags").channel_id.nunique().nlargest(16)
            st.html('<div class="chips">' + "".join(f"<span>{html.escape(x)}</span>" for x in t.index) + "</div>")

st.caption(f"Popular videos only, collected {info['collected_at'][:10]}. Groups under {MIN_N} videos are hidden.")

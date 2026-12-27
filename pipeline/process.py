"""Stage 3b: Apache Spark. Raw JSON -> cleaned Parquet (silver) -> analytics tables (gold)."""
import json
import sys
import time
import zoneinfo
from concurrent.futures import ThreadPoolExecutor

import pycountry
import pytz
from pyspark.ml import Pipeline
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import OneHotEncoder, StringIndexer, VectorAssembler
from pyspark.ml.regression import GBTRegressor, LinearRegression, RandomForestRegressor
from pyspark.sql import SparkSession, Window, functions as F

from config import CATEGORIES, COUNTRIES, GOLD, OTHER, RAW, SILVER, UNKNOWN

# Explicit schemas: faster than inference, and a changed API field fails visibly as nulls.
SEARCH = "search_category_id string, window int, rank int, video_id string"
VIDEO = """id string,
 snippet struct<publishedAt:string,channelId:string,title:string,description:string,
   channelTitle:string,tags:array<string>,categoryId:string,liveBroadcastContent:string>,
 contentDetails struct<duration:string,definition:string,caption:string>,
 statistics struct<viewCount:string,likeCount:string,commentCount:string>,
 status struct<madeForKids:boolean>"""
CHANNEL = """id string, snippet struct<title:string,country:string>,
 statistics struct<subscriberCount:string,hiddenSubscriberCount:boolean,videoCount:string>"""

DURATIONS = ["0-1 min", "1-3 min", "3-10 min", "10-20 min", "20-60 min", "60+ min"]
TIERS = ["<100K", "100K-1M", "1M-10M", "10M+"]
DAYPARTS = ["Night 0-6", "Morning 6-12", "Afternoon 12-18", "Evening 18-24"]
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

NUMERIC = ["log_subs", "duration_min", "age_days", "title_length", "tag_count",
           "description_length", "title_has_number", "title_has_question", "is_weekend"]
CATEGORICAL = ["category", "country", "daypart"]

# One time zone per country. Large countries get their most populous zone.
ZONES = {code: zones[0] for code, zones in pytz.country_timezones.items()}
ZONES.update({"US": "America/New_York", "BR": "America/Sao_Paulo", "RU": "Europe/Moscow",
              "CA": "America/Toronto", "AU": "Australia/Sydney", "MX": "America/Mexico_City",
              "ID": "Asia/Jakarta", "AR": "America/Argentina/Buenos_Aires", "ES": "Europe/Madrid",
              "PT": "Europe/Lisbon", "CL": "America/Santiago", "KZ": "Asia/Almaty"})
ZONES = {c: z for c, z in ZONES.items() if z in zoneinfo.available_timezones()}
ISO3 = {c.alpha_2: c.alpha_3 for c in pycountry.countries}
NAMES = {c.alpha_2: getattr(c, "common_name", c.name) for c in pycountry.countries}


def bucket(col, edges, labels):
    expr = F.when(col <= edges[0], labels[0])
    for edge, label in zip(edges[1:], labels[1:]):
        expr = expr.when(col <= edge, label)
    return F.when(col.isNull(), None).otherwise(expr.otherwise(labels[-1]))


def save(df, path):
    df.coalesce(1).write.mode("overwrite").parquet(str(path))


def viewer_mood(spark):
    """Scored comments per video. Shares need at least 10 comments to mean anything."""
    share = lambda n: F.when(F.col("scored") >= 10, F.col(n) / F.col("scored") * 100)
    return (spark.read.parquet(str(SILVER / "comment_sentiment")).groupBy("video_id").agg(
        F.count("*").alias("scored"),
        F.count_if(F.col("sentiment") == "positive").alias("positive"),
        F.count_if(F.col("sentiment") == "negative").alias("negative"))
        .withColumn("positive_share", share("positive"))
        .withColumn("negative_share", share("negative")))


def growth(spark, run, collected_at):
    """Views gained between the first and the latest time each video was observed."""
    files = [str(p) for p in sorted((RAW / "snapshots").glob("*.jsonl"))]
    schema = "video_id string, observed_at timestamp, views long"
    start = spark.read.schema(VIDEO).json(f"{run}/videos.jsonl").select(
        F.col("id").alias("video_id"), F.lit(collected_at).cast("timestamp").alias("observed_at"),
        F.col("statistics.viewCount").cast("long").alias("views"))
    seen = start.unionByName(spark.read.schema(schema).json(files)) if files else start
    seen = seen.join(start.select("video_id"), "video_id", "left_semi")
    return (seen.groupBy("video_id").agg(
        F.min_by("views", "observed_at").alias("first"), F.max_by("views", "observed_at").alias("last"),
        ((F.unix_timestamp(F.max("observed_at")) - F.unix_timestamp(F.min("observed_at"))) / 3600
         ).alias("hours"))
        .filter("hours >= 1").withColumn("gained", F.col("last") - F.col("first"))
        .withColumn("per_hour", F.col("gained") / F.col("hours")))


def clean(spark, run, collected_at):
    search = spark.read.schema(SEARCH).json(f"{run}/search.jsonl")
    videos = spark.read.schema(VIDEO).json(f"{run}/videos.jsonl")
    channels = spark.read.schema(CHANNEL).json(f"{run}/channels.jsonl")

    # A video can surface in several searches: keep its best rank.
    best = Window.partitionBy("video_id").orderBy("rank", "window")
    hits = (search.withColumn("n", F.row_number().over(best)).filter("n = 1")
            .select("video_id", "rank"))

    part = lambda unit: F.coalesce(
        F.regexp_extract("contentDetails.duration", rf"(\d+){unit}", 1).try_cast("long"), F.lit(0))
    v = (videos.dropDuplicates(["id"]).select(
        F.col("id").alias("video_id"), F.col("snippet.channelId").alias("channel_id"),
        F.col("snippet.title").alias("title"), F.col("snippet.channelTitle").alias("channel"),
        F.to_timestamp("snippet.publishedAt").alias("published_utc"),
        F.col("snippet.categoryId").alias("category_id"),
        F.coalesce("snippet.tags", F.array().cast("array<string>")).alias("tags"),
        F.length(F.coalesce("snippet.description", F.lit(""))).alias("description_length"),
        F.col("statistics.viewCount").cast("long").alias("views"),
        F.col("statistics.likeCount").cast("long").alias("likes"),
        F.col("statistics.commentCount").cast("long").alias("comments"),
        (part("D") * 86400 + part("H") * 3600 + part("M") * 60 + part("S")).alias("duration_sec"),
    ))
    c = channels.dropDuplicates(["id"]).select(
        F.col("id").alias("channel_id"),
        F.when(~F.coalesce("statistics.hiddenSubscriberCount", F.lit(False)),
               F.col("statistics.subscriberCount").cast("long")).alias("subscribers"),
        F.col("snippet.country").alias("country_code"))

    valid = v.filter((F.col("duration_sec") > 0) & (F.col("views") > 0)
                     & F.col("category_id").isin(list(CATEGORIES)))

    lookup = lambda d: F.create_map(*[F.lit(x) for kv in d.items() for x in kv])
    df = hits.join(valid, "video_id").join(c, "channel_id", "left")
    code = F.col("country_code")
    zone = F.try_element_at(lookup(ZONES), code)
    # Local publish time is unknown (null) when the channel does not state a country.
    local = F.from_utc_timestamp("published_utc", zone)
    df = (df.withColumn("local_time", local)
          .withColumn("category", lookup(CATEGORIES)[F.col("category_id")])
          .withColumn("country", F.when(code.isNull(), UNKNOWN).otherwise(
              F.coalesce(F.try_element_at(lookup(COUNTRIES), code), F.lit(OTHER))))
          .withColumn("country_iso3", F.try_element_at(lookup(ISO3), code))
          .withColumn("country_name", F.try_element_at(lookup(NAMES), code))
          .withColumn("published_date", F.to_date("published_utc"))
          .withColumn("age_days", F.datediff(F.lit(collected_at[:10]).cast("date"),
                                             F.col("published_date")))
          .withColumn("views_per_day", F.col("views") / F.greatest("age_days", F.lit(1)))
          # Hidden likes or disabled comments stay null: they are unknown, not zero.
          .withColumn("engagement_rate", (F.col("likes") + F.col("comments")) / F.col("views") * 100)
          .withColumn("like_rate", F.col("likes") / F.col("views") * 100)
          .withColumn("comment_rate", F.col("comments") / F.col("views") * 100)
          .withColumn("duration_min", F.col("duration_sec") / 60)
          .withColumn("duration_bucket",
                      bucket(F.col("duration_min"), [1, 3, 10, 20, 60], DURATIONS))
          .withColumn("format", F.when(F.col("duration_min") <= 3, "Short (3 min or less)")
                      .otherwise("Long (over 3 min)"))
          .withColumn("channel_tier", bucket(F.col("subscribers"), [99_999, 999_999, 9_999_999], TIERS))
          .withColumn("log_subs", F.log10(F.col("subscribers") + 1))
          .withColumn("publish_hour", F.hour("local_time"))
          # Explicit null check: element_at with a null index returned the last label here.
          .withColumn("daypart", F.when(F.col("local_time").isNotNull(), F.element_at(
              F.array(*map(F.lit, DAYPARTS)), (F.floor(F.col("publish_hour") / 6) + 1).cast("int"))))
          .withColumn("weekday", F.when(F.col("local_time").isNotNull(), F.element_at(
              F.array(*map(F.lit, DAYS)), F.weekday("local_time") + 1)))
          .withColumn("is_weekend", 
                      # Without a country, the UTC day is the closest available answer.
                      (F.weekday(F.coalesce("local_time", "published_utc")) >= 5).cast("int"))
          .withColumn("title_length", F.length("title"))
          .withColumn("title_has_number", F.col("title").rlike(r"\d").cast("int"))
          .withColumn("title_has_question", F.col("title").rlike(r"[?？]").cast("int"))
          .withColumn("tag_count", F.size("tags"))
          .join(viewer_mood(spark), "video_id", "left")
          .drop("local_time")).cache()

    quality = [
        ("Search hits collected", search.count()),
        ("Unique video records returned", v.count()),
        ("After removing live streams, zero-view and out-of-scope categories", valid.count()),
        ("Unique videos analysed", df.count()),
        ("Unique channels analysed", df.select("channel_id").distinct().count()),
        ("Videos with hidden likes or comments",
         df.filter("engagement_rate is null").count()),
        ("Videos whose channel states no country", df.filter(F.col("country") == UNKNOWN).count()),
    ]
    return df, quality


def spearman(spark, df):
    """Diagnostic: Spearman = Pearson correlation of average ranks."""
    features = {"log_subs": "Channel subscribers", "duration_min": "Video length",
                "title_length": "Title length", "tag_count": "Number of tags",
                "description_length": "Description length", "is_weekend": "Published on weekend",
                "title_has_number": "Number in title", "title_has_question": "Question in title",
                "publish_hour": "Publish hour", "age_days": "Video age",
                "positive_share": "Positive comments", "negative_share": "Negative comments"}
    targets = {"views": "Views", "engagement_rate": "Engagement rate"}

    def ranked(d, col):
        return (d.withColumn("r", F.rank().over(Window.orderBy(col)))
                .withColumn("c", F.count("*").over(Window.partitionBy(col)))
                .withColumn("r_" + col, F.col("r") + (F.col("c") - 1) / 2).drop("r", "c"))
    rows = []
    for t, tname in targets.items():
        for f, fname in features.items():
            d = df.select(f, t).dropna()
            if d.agg(F.count_distinct(f)).first()[0] < 2:
                rows.append((tname, fname, None, d.count()))  # constant input: undefined
                continue
            d = ranked(ranked(d, f), t)
            r, n = d.agg(F.corr("r_" + f, "r_" + t), F.count("*")).first()
            rows.append((tname, fname, float(r), n))
    return spark.createDataFrame(rows, "target string, feature string, spearman double, n long")


def model_pipeline(regressor):
    idx = [c + "_i" for c in CATEGORICAL]
    vec = [c + "_v" for c in CATEGORICAL]
    return Pipeline(stages=[
        StringIndexer(inputCols=CATEGORICAL, outputCols=idx, handleInvalid="keep"),
        OneHotEncoder(inputCols=idx, outputCols=vec),
        VectorAssembler(inputCols=NUMERIC + vec, outputCol="features"),
        regressor])


def predict(spark, df):
    """Predictive: views from what is known at upload time.

    All videos of a channel fall on the same side of the split, so the score
    measures performance on channels the model has never seen.
    """
    data = (df.fillna("Unknown", ["daypart"]).dropna(subset=NUMERIC + CATEGORICAL + ["views"])
            .withColumn("label", F.log10("views"))
            .withColumn("fold", F.crc32("channel_id") % 5)).cache()
    train, test = data.filter("fold > 0").cache(), data.filter("fold = 0").cache()
    mean = train.agg(F.avg("label")).first()[0]
    common = dict(featuresCol="features", labelCol="label")
    models = {
        "Linear regression": LinearRegression(regParam=0.01, **common),
        "Random forest": RandomForestRegressor(numTrees=150, maxDepth=8, seed=7, **common),
        "Gradient-boosted trees": GBTRegressor(maxIter=60, maxDepth=4, stepSize=0.08,
                                              subsamplingRate=0.8, seed=7, **common)}
    ev = RegressionEvaluator(labelCol="label", predictionCol="prediction")

    def score(name, pred):
        typical = pred.agg(F.expr("percentile(abs(label - prediction), 0.5)")).first()[0]
        return (name, float(ev.evaluate(pred, {ev.metricName: "r2"})),
                float(ev.evaluate(pred, {ev.metricName: "rmse"})), float(10 ** typical),
                train.count(), test.count())

    # Choose the model by cross-validation inside the training channels; the
    # test channels are only used to report how the choice performs.
    def cv_rmse(job):
        name, k = job
        fitted = model_pipeline(models[name]).fit(train.filter(F.col("fold") != k))
        return name, ev.evaluate(fitted.transform(train.filter(F.col("fold") == k)),
                                 {ev.metricName: "rmse"})

    train.count()  # fill the cache once before the parallel fits read it
    cv = {name: 0.0 for name in models}
    with ThreadPoolExecutor(4) as pool:
        for name, rmse in pool.map(cv_rmse, [(n, k) for n in models for k in range(1, 5)]):
            cv[name] += rmse / 4
    best = min(cv, key=cv.get)

    scores = [score("Baseline (average)", test.withColumn("prediction", F.lit(mean))) + (None, False)]
    for name, reg in models.items():
        fitted = model_pipeline(reg).fit(train)
        pred = fitted.transform(test).cache()
        scores.append(score(name, pred) + (float(cv[name]), name == best))
        if name == best:
            chosen, chosen_pred = fitted, pred
    metrics = spark.createDataFrame(
        scores, "model string, r2 double, rmse_log10 double, typical_error_factor double, "
                "n_train long, n_test long, cv_rmse double, chosen boolean")

    # Permutation importance on unseen channels: how much worse without this input?
    base = ev.evaluate(chosen_pred, {ev.metricName: "rmse"})
    names = {"log_subs": "Channel subscribers", "duration_min": "Video length",
             "age_days": "Video age", "title_length": "Title length", "tag_count": "Number of tags",
             "description_length": "Description length", "title_has_number": "Number in title",
             "title_has_question": "Question in title", "is_weekend": "Weekend",
             "category": "Category", "country": "Creator country", "daypart": "Time of day"}
    ordered = test.withColumn("row", F.row_number().over(Window.orderBy("video_id"))).cache()
    imp = []
    for col, label in names.items():
        shuffled = ordered.select("video_id", col).withColumn(
            "row", F.row_number().over(Window.orderBy(F.xxhash64("video_id", F.lit(col)))))
        mixed = ordered.drop(col).join(shuffled.select("row", col), "row")
        imp.append((label, float(ev.evaluate(chosen.transform(mixed), {ev.metricName: "rmse"}) - base)))
    importance = spark.createDataFrame(imp, "feature string, rmse_increase double")

    low, high = chosen_pred.agg(F.expr("percentile(label - prediction, array(0.1, 0.9))")).first()[0]
    holdout = chosen_pred.select("title", "channel", "category", "country", "views",
                                 F.pow(F.lit(10.0), "prediction").alias("predicted_views"))
    return chosen, metrics, importance, holdout, low, high


def scenarios(spark, df, model, low, high):
    """Prescriptive: score every plan a creator could choose, and attach observed evidence."""
    # One partition per table: a cross join multiplies partition counts, and the
    # default of one per CPU core would turn this small grid into thousands of tasks.
    table = lambda col, values, kind="string": spark.createDataFrame(
        [(x,) for x in values], f"{col} {kind}").coalesce(1)
    typical = df.groupBy("channel_tier").agg(
        F.expr("percentile(log_subs, 0.5)").alias("log_subs")).dropna().coalesce(1)
    lengths = df.groupBy("duration_bucket").agg(
        F.expr("percentile(duration_min, 0.5)").alias("duration_min")).coalesce(1)
    style = df.agg(*[F.expr(f"percentile({c}, 0.5)").alias(c)
                     for c in ("title_length", "tag_count", "description_length")])
    grid = (table("category", CATEGORIES.values())
            .crossJoin(table("country", [*COUNTRIES.values(), OTHER]))
            .crossJoin(typical).crossJoin(lengths).crossJoin(table("daypart", DAYPARTS))
            .crossJoin(table("is_weekend", [0, 1], "int")).crossJoin(style)
            .withColumn("title_has_number", F.lit(0)).withColumn("title_has_question", F.lit(0))
            .withColumn("age_days", F.lit(30)))
    evidence = df.groupBy("category", "channel_tier", "duration_bucket").agg(
        F.count("*").alias("similar_videos"),
        F.expr("percentile(engagement_rate, 0.5)").alias("observed_engagement"))
    p = F.col("prediction")
    return (model.transform(grid)
            .withColumn("predicted_views", F.pow(F.lit(10.0), p))
            .withColumn("low", F.pow(F.lit(10.0), p + low))
            .withColumn("high", F.pow(F.lit(10.0), p + high))
            .join(evidence, ["category", "channel_tier", "duration_bucket"], "left")
            .fillna(0, ["similar_videos"])
            .select("category", "country", "channel_tier", "duration_bucket", "daypart", "is_weekend",
                    "predicted_views", "low", "high", "similar_videos", "observed_engagement"))


def main():
    runs = [p.parent for p in sorted(RAW.glob("run_date=*/manifest.json"))]
    if not runs:
        sys.exit("No finished collection found. Run the collect step first.")
    run = runs[-1]
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    started = time.time()
    spark = (SparkSession.builder.appName("youtube-analytics").master("local[*]")
             .config("spark.sql.session.timeZone", "UTC")
             .config("spark.sql.shuffle.partitions", "8")
             .config("spark.driver.memory", "2g")
             .config("spark.ui.showConsoleProgress", "false").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")

    df, quality = clean(spark, run, manifest["collected_at"])
    save(df, SILVER / "videos")
    videos = df
    print("Cleaning done:", dict(quality))

    save(spearman(spark, videos), GOLD / "correlations")
    save(growth(spark, run, manifest["collected_at"]), GOLD / "growth")
    model, metrics, importance, holdout, low, high = predict(spark, videos)
    save(metrics, GOLD / "model_metrics")
    save(importance, GOLD / "importance")
    save(holdout, GOLD / "holdout")
    save(scenarios(spark, videos, model, low, high), GOLD / "scenarios")
    metrics.show(truncate=False)

    info = {**manifest, "run": run.name, "spark_version": spark.version, "quality": quality,
            "mood": json.loads((SILVER / "comment_sentiment.json").read_text()),
            "snapshots": len(list((RAW / "snapshots").glob("*.jsonl"))),
            "raw_mb": sum(p.stat().st_size for p in run.rglob("*") if p.is_file()) / 1e6,
            "spark_seconds": round(time.time() - started)}
    (GOLD / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    spark.stop()
    print("Spark processing complete.")


if __name__ == "__main__":
    main()

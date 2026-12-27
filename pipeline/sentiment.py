"""Stage 3a: Spark scores how viewers feel, using a multilingual transformer model.

Model: cardiffnlp/twitter-xlm-roberta-base-sentiment (8-bit ONNX build), trained on
social media text in many languages. It runs inside Spark workers, on this machine.
tests/evaluate_sentiment.py measures its accuracy on human-labelled tweets.
"""
import json
import os
import sys
from pathlib import Path

import pandas as pd
from pyspark.sql import SparkSession, functions as F

from config import GOLD, RAW, SILVER

MODEL = Path(os.environ.get("SENTIMENT_MODEL", Path.home() / ".cache/youtube-analytics/sentiment"))
PER_VIDEO = 25        # the most relevant comments of each video are scored
WORKERS = 3           # each worker loads its own copy of the model (about 0.5 GB)
COMMENTS = ("video_id string, status string, "
            "comments array<struct<text:string,likes:long,published_at:string>>")
# Pictographs, without skin tones, gender signs and flag letters.
EMOJI = r"[\x{1F300}-\x{1F3FA}\x{1F400}-\x{1FAFF}\x{2600}-\x{263F}\x{2644}-\x{27BF}]"


def score(batches):
    import numpy as np
    import onnxruntime as ort
    from tokenizers import Tokenizer
    labels = json.loads((MODEL / "config.json").read_text())["id2label"]
    tokenizer = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
    tokenizer.enable_truncation(64)
    tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    model = ort.InferenceSession(str(MODEL / "model.onnx"), options, providers=["CPUExecutionProvider"])
    for df in batches:
        df = df.iloc[df.text.str.len().argsort()]  # similar lengths together = less padding
        names, confidence = [], []
        for start in range(0, len(df), 64):
            enc = tokenizer.encode_batch(df.text.iloc[start:start + 64].tolist())
            logits = model.run(None, {
                "input_ids": np.array([e.ids for e in enc], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64)})[0]
            p = np.exp(logits - logits.max(axis=1, keepdims=True))
            p /= p.sum(axis=1, keepdims=True)
            for row in p:
                top = int(row.argmax())
                names.append(labels[str(top)].lower())
                confidence.append(float(row[top]))
        yield pd.DataFrame({"video_id": df.video_id.values, "likes": df.likes.values,
                            "sentiment": names, "confidence": confidence})


def main():
    runs = sorted(p.parent for p in RAW.glob("run_date=*/manifest.json"))
    if not runs or not (runs[-1] / "comments.jsonl").exists():
        sys.exit("No comments found. Run the collect step first.")
    source = runs[-1] / "comments.jsonl"
    marker = SILVER / "comment_sentiment.json"
    stamp = {"run": runs[-1].name, "bytes": source.stat().st_size, "per_video": PER_VIDEO,
             "rules": 2}  # raise when scoring changes, to force a rescore
    if marker.exists() and json.loads(marker.read_text())["source"] == stamp:
        print("Comments of this run are already scored.")
        return
    os.environ["PYSPARK_PYTHON"] = sys.executable  # workers need this environment's packages
    spark = (SparkSession.builder.appName("comment-sentiment").master("local[*]")
             .config("spark.sql.shuffle.partitions", "8").config("spark.driver.memory", "1g")
             .config("spark.sql.execution.arrow.maxRecordsPerBatch", "2048")
             .config("spark.ui.showConsoleProgress", "false").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")

    every = (spark.read.schema(COMMENTS).json(str(source)).dropDuplicates(["video_id"])
             .select("video_id", F.posexplode("comments").alias("pos", "c"))
             .select("video_id", "pos", F.trim("c.text").alias("text"), F.col("c.likes").alias("likes"))
             .filter("text != ''")).cache()
    masked = F.regexp_replace(F.regexp_replace("text", r"@\S+", "@user"), r"https?://\S+", "http")
    scored = (every.filter(F.col("pos") < PER_VIDEO)
              .select("video_id", "likes", F.substring(masked, 1, 400).alias("text"))
              .repartition(WORKERS)
              .mapInPandas(score, "video_id string, likes long, sentiment string, confidence double"))
    scored.write.mode("overwrite").parquet(str(SILVER / "comment_sentiment"))

    # Emojis need no model, so all comments are used. Each counts once per comment.
    (every.select("video_id", F.explode(F.array_distinct(
        F.regexp_extract_all("text", F.lit(EMOJI), F.lit(0)))).alias("emoji"))
     .groupBy("video_id", "emoji").agg(F.count("*").alias("comments"))
     .coalesce(1).write.mode("overwrite").parquet(str(GOLD / "emoji")))

    done = spark.read.parquet(str(SILVER / "comment_sentiment"))
    counts = {r["sentiment"]: r["count"] for r in done.groupBy("sentiment").count().collect()}
    marker.write_text(json.dumps({"source": stamp, "comments": every.count(), "scored": counts}))
    print(f"{every.count():,} comments read, {sum(counts.values()):,} scored: {counts}")
    spark.stop()


if __name__ == "__main__":
    main()

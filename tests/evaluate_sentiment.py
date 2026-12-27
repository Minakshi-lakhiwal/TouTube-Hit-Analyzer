"""Measures the sentiment step on human-labelled tweets in 8 languages.

Data: test split of cardiffnlp/tweet_sentiment_multilingual (870 tweets per language).
It runs the same score() function that the Spark job uses.
"""
import json
import sys
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
import sentiment  # noqa: E402

BASE = "https://huggingface.co/datasets/cardiffnlp/tweet_sentiment_multilingual/resolve/main/data"
LANGUAGES = ["arabic", "english", "french", "german", "hindi", "italian", "portuguese", "spanish"]
LABELS = ["negative", "neutral", "positive"]


def fetch(language):
    r = requests.get(f"{BASE}/{language}/test.jsonl", timeout=60)
    r.raise_for_status()
    df = pd.DataFrame([json.loads(x) for x in r.content.decode("utf-8").split("\n") if x.strip()])
    return df.assign(language=language, truth=df.label.map(lambda x: LABELS[int(x)]))


def macro_f1(truth, guess):
    scores = []
    for c in LABELS:
        hit = ((truth == c) & (guess == c)).sum()
        scores.append(2 * hit / max(1, (truth == c).sum() + (guess == c).sum()))
    return sum(scores) / len(scores)


def main():
    df = pd.concat([fetch(x) for x in LANGUAGES], ignore_index=True)
    df["video_id"], df["likes"] = df.index, 0
    guess = pd.concat(sentiment.score([df])).set_index("video_id").sentiment
    df["guess"] = guess.reindex(df.index)
    swapped = df.truth.ne("neutral") & df.guess.ne("neutral") & df.truth.ne(df.guess)
    print(f"Accuracy {(df.truth == df.guess).mean():.1%}, macro F1 {macro_f1(df.truth, df.guess):.3f} "
          f"on {len(df):,} tweets (always guessing one class: {df.truth.value_counts(normalize=True).max():.1%})")
    print(f"Positive and negative swapped: {swapped.mean():.1%}")
    print("By language:", {k: f"{(g.truth == g.guess).mean():.0%}" for k, g in df.groupby("language")})


if __name__ == "__main__":
    main()

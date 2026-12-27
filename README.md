# YouTube Hit Analyzer

An end-to-end big data pipeline and interactive dashboard that studies what popular YouTube videos have in common, how viewers feel about them, and which ones are growing right now.

**Stack:** Python, Apache Spark (Spark SQL, MLlib), ONNX Runtime with a multilingual transformer, Parquet, Streamlit, Plotly, GitHub Actions

![Viewer mood](docs/mood.png)

| Why (diagnostic) | What next (prescriptive) |
|---|---|
| ![Diagnostic](docs/diagnostic.png) | ![Planner](docs/planner.png) |

## Architecture

```mermaid
flowchart LR
  A[YouTube Data API v3] -->|videos, channels, comments| B[(Raw: JSON Lines)]
  A -->|repeated view snapshots| B
  B --> C[Spark: clean and join]
  B --> D[Spark + transformer: comment sentiment]
  C --> E[(Silver: Parquet)]
  D --> E
  E --> F[Spark MLlib: predict and recommend]
  F --> G[(Gold: Parquet)]
  E --> H[Streamlit dashboard]
  G --> H
```

## Results

From the collection of 27 December 2026:

| | |
|---|---|
| Data | 1,353 popular videos, 921 channels, 103,447 comments |
| Sentiment accuracy | 69% on 6,960 human-labelled tweets in 8 languages (chance: 33%), from 56% in Hindi to 76% in Portuguese |
| View prediction | R² 0.50 on channels the model never saw; half of predictions within 1.5x of the real count (average-based guess: 1.9x) |

**Findings**

- In 8 of 9 categories, 1-3 minute videos get more engagement than videos under a minute.
- Music gets the most positive comments (66%). Gaming is the only category with more negative than positive ones.
- Happier comments do not mean more likes: videos with over 80% positive comments get about 0.7x the likes per view of those under 20%.
- Publishing time adds almost nothing to the view prediction.

## Engineering notes

- **Sampling bias found and fixed.** Region-based searches returned 58-81% the same videos, so the collector now slices by category, length and month instead.
- **No leakage between channels.** All videos of a channel stay on one side of the train/test split, and the model is chosen by cross-validation on training channels only.
- **Decisions are measured.** Treating low-confidence sentiment as neutral looked sensible, but the benchmark showed it cut accuracy (Hindi 56% to 44%), so it was removed.
- **Restartable.** Collection resumes after an interruption or a quota limit without repeating finished requests.
- **Private by design.** Commenter names are never requested from the API.

## Run it

Needs Linux or WSL, Java 17 and Python 3.12. From PowerShell, put `wsl -d Ubuntu-24.04` in front of each command.

```bash
bash run.sh setup       # once: Python packages and a 280 MB sentiment model
bash run.sh test        # whole pipeline on invented data, no API key needed
bash run.sh collect     # videos, channels, comments -> data/raw
bash run.sh process     # Spark -> data/silver, data/gold
bash run.sh dashboard   # http://localhost:8501
bash run.sh track       # optional, an hour or more later: view snapshot for growth, then process again
```

`collect` needs a free key: enable **YouTube Data API v3** at https://console.cloud.google.com, create an API key, copy `.env.example` to `.env` and paste it there. Never commit `.env`. One collection uses 81 of the 100 free daily searches.

## Files

| File | Role |
|---|---|
| `pipeline/collect.py`, `comments.py`, `track.py` | Collection into the raw layer |
| `pipeline/sentiment.py` | Comment sentiment and emojis in Spark |
| `pipeline/process.py` | Cleaning, correlations, growth, models, recommendations |
| `dashboard/app.py` | Dashboard |
| `tests/` | End-to-end test and sentiment benchmark |

## Limits

- The sample is popular videos only, so it describes hits, not average uploads.
- Sentiment was measured on tweets, not YouTube comments. Slang and sarcasm cause errors, so trust category patterns over single videos.
- Correlation is not proof of cause.

Sentiment model: [cardiffnlp/twitter-xlm-roberta-base-sentiment](https://huggingface.co/cardiffnlp/twitter-xlm-roberta-base-sentiment).

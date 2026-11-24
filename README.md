# Civil Unrest Event Extraction and Prediction (India, Farmers' Protest tweets)

Pipeline: **social media posts -> event extraction -> state/day features -> unrest *surge* forecasting**,
validated against GDELT protest events.

Research question: how can event extraction from informal social media text be adapted to civil-unrest
triggers and arguments, and how well do the extracted event sequences predict emergence or escalation of unrest?

## Project status

| Stage | Owner | Status | Files |
|---|---|---|---|
| Data download, cleaning, 20k sample | Member 1 | Done | `src/preprocess.py`, `src/clean_posts.py` |
| Ground-truth labels (GDELT surge label) | Member 1 | Done | `src/labels.py`, `data/processed/labels.csv` |
| Gold annotation template (100 posts) | Member 1 | Template ready, **annotation pending** | `data/gold/gold_100_template.csv` |
| Event extraction (triggers, actors, location, scale) | Member 2 | Done | `src/extract.py`, `src/lexicon.py` |
| Aggregation + forecasting (XGBoost / LSTM) | Member 3 | Done | `src/aggregate.py`, `src/forecast.py` |
| Evaluation + Streamlit demo | Member 4 | **Done** | `src/evaluate.py`, `app.py` |
| Report | Member 1 | In progress | `docs/` |

Please **do not recreate** anything marked Done. Pull it and build on it.

## Folder structure
```
.
├── data/
│   ├── raw/                  # gdelt_india_protests.csv only (other raw files are not on GitHub)
│   ├── processed/
│   │   ├── posts.csv                  # 20,000 cleaned tweets for the extractor
│   │   ├── post_counts.csv            # daily tweet counts per state (from ALL 180k tweets that have a state)
│   │   ├── labels.csv                 # forecasting labels, 14 states x ~373 days
│   │   ├── extracted_events.csv       # Member 2 output: structured events from 20k tweets
│   │   ├── features.csv               # Member 3 output: state x day feature matrix
│   │   ├── metrics.json               # Member 3 output: XGBoost + LSTM test-set metrics
│   │   ├── test_predictions.csv       # Member 3 output: best-model predictions on test set
│   │   └── evaluation_results.json    # Member 4 output: extraction evaluation vs. gold
│   └── gold/
│       ├── gold_100_template.csv      # 100 posts to hand-annotate (extraction evaluation)
│       └── gold_100.csv               # completed annotations — save here when done
├── models/
│   ├── xgboost_model.json             # trained XGBoost classifier
│   ├── lstm_weights.npz               # trained LSTM weights (NumPy)
│   └── scaler.pkl                     # StandardScaler fitted on train set
├── src/
│   ├── preprocess.py         # raw tweets+users -> posts_full / posts / post_counts
│   ├── labels.py             # GDELT -> labels.csv (also merges Telangana into Andhra Pradesh)
│   ├── make_gold_template.py # picks the 100 posts to annotate
│   ├── clean_posts.py        # removes cut-off link fragments, &amp;, stray @
│   ├── lexicon.py            # event-type taxonomy, trigger regexes, escalation rules
│   ├── extract.py            # event extraction pipeline (Member 2)
│   ├── aggregate.py          # feature aggregation pipeline (Member 3)
│   ├── forecast.py           # XGBoost + LSTM training and evaluation (Member 3)
│   └── evaluate.py           # extraction evaluation vs. gold annotations (Member 4)
├── notebooks/                # exploration (explore2.py)
├── app.py                    # Streamlit demo (Member 4)
├── requirements.txt
└── README.md
```

## Setup
```
git clone <repo-url>
cd <repo-folder>
python -m venv venv
venv\Scripts\activate        # Windows   (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
```
Heavy models (`facebook/bart-large-mnli`, `dslim/bert-base-NER`) are easiest on Google Colab or Kaggle (free GPU).

## Running the Streamlit demo

All pre-computed outputs (metrics, predictions, evaluation results) are already committed, so the
demo runs **immediately without re-training anything**.

```
# Make sure your virtual environment is activated first
streamlit run app.py
```

The app opens in your browser at `http://localhost:8501` and has three tabs:

| Tab | What it shows |
|---|---|
| **Live Extraction** | Paste any tweet — the extractor returns event type, actor, location, target, scale, and escalation in real time |
| **Forecast Explorer** | Browse per-state surge predictions over the test period with an interactive time-series chart |
| **Model Dashboard** | XGBoost vs. LSTM metrics (F1, ROC-AUC, confusion matrices) + extraction evaluation scores |

## Running the evaluation script

Compares Member 2's extractor output against the gold annotations and prints a full field-by-field report:

```
python -m src.evaluate
```

- Uses `data/gold/gold_100.csv` if it exists (fully annotated).
- Falls back to `data/gold/gold_100_template.csv` (partially annotated — only annotated rows are scored).
- Saves results to `data/processed/evaluation_results.json`.

## Data files (data contracts)

**`posts.csv`** : `post_id, text, date, region, source`
- `text`: cleaned tweet (no links, no @mentions, `#` removed so hashtags become plain words).
- `region`: the state from the **author's profile location**, NOT where the event happened. Extract the event location from the text.
- 23 regions appear here, but only 14 are used for forecasting (see below).
- **Every tweet contains the FarmersProtest hashtag.** Remove tokens like `FarmersProtest` before keyword matching, otherwise every post looks like a protest event.

**`post_counts.csv`** : `region, date, n_posts` (tweet volume per state per day, all 180,806 tweets with a state).

**`labels.csv`** : `region, date, events_today, events_next3d, baseline_next3d, protest_next_3d`
- `protest_next_3d = 1` when GDELT protest events in the next 3 days exceed 1.5x the state's own average of the past 28 days (and are at least 3). It measures a **surge/escalation**, not "any protest".
- 14 forecast regions: Andhra Pradesh & Telangana, Bihar, Delhi, Gujarat, Haryana, Jammu and Kashmir, Karnataka, Kerala, Maharashtra, Punjab, Rajasthan, Tamil Nadu, Uttar Pradesh, West Bengal.
- Positive rate is 22.7%. Dates 2020-11-14 to 2021-11-21. About 8% of rows have no tweets that day: fill `n_posts` with 0.
- Split by **time** (train on earlier dates, test on later ones), never randomly.
- Use `events_*` and `baseline_*` columns only to build/inspect labels, never as model features (that would leak the answer).

**`gold_100_template.csv`** : 100 posts (70 with unrest keywords, 30 without, so it is deliberately enriched with event-like posts). Annotators 1 to 4 each fill 25 rows: `trigger, event_type, actor, location, target, scale, escalation`. Save the finished sheet as `data/gold/gold_100.csv`.

## Big file not on GitHub
`posts_full.csv` (831,020 cleaned tweets, ~170 MB) is on Drive: `<PASTE_DRIVE_LINK_HERE>`.
Download it into `data/processed/`. It is git-ignored, so it never gets committed by accident.
Member 3 can use it for keyword-based daily features over the whole data.

## Reproducing the data (only if you need to)
Raw Kaggle files are not in the repo. Order: `preprocess.py` -> `labels.py` -> `make_gold_template.py` -> `clean_posts.py`.
Do not re-run these just to use the project, the processed files are already committed.

Sources:
- Tweets: Kaggle, *Farmers Protest Tweets Dataset (CSV)* (prathamsharma123), tweets + users files, Nov 2020 to Nov 2021.
- Ground truth: GDELT 2.0 events via BigQuery (`gdelt-bq.gdeltv2.events`), root event code 14 (protest), India, 2020-11-01 to 2021-11-30, grouped by day and state code:
```sql
SELECT SQLDATE AS date, ActionGeo_ADM1Code AS state_code, COUNT(*) AS n_events,
       SUM(NumMentions) AS n_mentions, AVG(AvgTone) AS avg_tone
FROM `gdelt-bq.gdeltv2.events`
WHERE ActionGeo_CountryCode = 'IN' AND EventRootCode = '14'
  AND SQLDATE BETWEEN 20201101 AND 20211130
GROUP BY date, state_code ORDER BY date
```
GDELT state codes are old FIPS codes, mapped to state names inside `labels.py`. Telangana is inside the Andhra Pradesh code, so both are merged.

## Known limitations (also for the report)
- `region` is the author's self-reported profile location. Only about 22% of tweets have a usable state.
- GDELT is machine-coded from news, so it is noisier than ACLED. The `IN` / `IN00` codes (no state) are dropped.
- All tweets are about one movement, so there are no "calm" tweets. Calm vs. surge days come from GDELT labels.
- English only. Hindi/Punjabi-script tweets were removed. Chandigarh and the 8 other small regions have too little GDELT data to forecast.
- Tweet text is third-party data. Keep this repository private and do not redistribute it.

## Git rules for the team
- One branch per person: `member2-extraction`, `member3-forecast`, `member4-demo`. Work only in your own files.
- `git pull` before `git push`. Open a Pull Request into `main`.
- Never commit the `venv/`, API keys, `.env`, or files over 100 MB.

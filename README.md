# CreatorLens — YouTube Audience Intelligence System

Convert raw YouTube comments into strategic intelligence for creators.

---

## Project Structure

```
CreatorLens/
├── config/
│   └── config.yaml               # All tunable parameters
├── src/
│   ├── ingestion/
│   │   └── youtube_client.py     # YouTube API v3 + synthetic data generator
│   ├── preprocessing/
│   │   └── cleaner.py            # Text cleaning, emoji extraction, quality scoring
│   ├── embeddings/
│   │   └── encoder.py            # Multilingual sentence embeddings (50+ languages)
│   ├── clustering/
│   │   └── cluster_engine.py     # UMAP + HDBSCAN + TF-IDF topic labels
│   ├── sentiment/
│   │   └── sentiment_engine.py   # RoBERTa sentiment + keyword-based emotion
│   ├── intent/
│   │   └── intent_classifier.py  # Hybrid: rules → embedding → zero-shot
│   ├── trends/
│   │   └── trend_detector.py     # Rising topics, demand surges, content gaps
│   ├── insights/
│   │   └── insight_engine.py     # Rule-based strategic report (LLM-ready)
│   └── utils/
│       └── logger.py             # Logging + config loading
├── notebooks/
│   ├── 01_ingestion.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_embeddings_clustering.ipynb   # Enable GPU
│   ├── 04_sentiment_intent.ipynb        # Enable GPU
│   ├── 05_trends.ipynb
│   ├── 06_insights.ipynb
│   └── 07_dashboard.ipynb
├── data/
│   ├── raw/                      # Raw comments from API / synthetic
│   ├── processed/                # Cleaned, clustered, annotated
│   └── outputs/                  # Charts, reports, trend data
└── requirements.txt
```

---

## Setup on Google Colab

### Step 1: Upload to Google Drive

Upload the entire `CreatorLens/` folder to your Google Drive.
Default path: `My Drive/CreatorLens/`

If you use a different path, update `PROJECT_ROOT` in every notebook.

### Step 2: Run notebooks in order

| Notebook | GPU Needed | Runtime |
|----------|-----------|---------|
| 01_ingestion | No | ~1 min |
| 02_preprocessing | No | ~2 min |
| 03_embeddings_clustering | **Yes (T4)** | ~5 min |
| 04_sentiment_intent | **Yes (T4)** | ~5 min |
| 05_trends | No | ~1 min |
| 06_insights | No | ~1 min |
| 07_dashboard | No | Runs until stopped |

To enable GPU: Runtime → Change Runtime Type → T4 GPU

### Step 3: Configure

Edit `config/config.yaml` to tune any parameter:
- Clustering sensitivity: `hdbscan_min_cluster_size`
- Intent strategy: `intent.strategy` (hybrid / embedding / rules)
- Trend window: `trends.window_days`

---

## Development Mode (No API Key)

Set `USE_SYNTHETIC = True` in notebook 01. This generates 1000 realistic
synthetic comments with ground-truth intent labels — useful for testing and
validating the full pipeline before connecting to real data.

---

## Key Design Decisions

**Why HDBSCAN over KMeans?**
YouTube comments don't form spherical clusters. HDBSCAN handles arbitrary
cluster shapes and naturally marks noise/outliers as -1 rather than forcing
them into a cluster.

**Why paraphrase-multilingual-MiniLM-L12-v2?**
50+ language support including Hindi/Hinglish. 384-dim is small enough to run
fast on T4 while being semantically rich enough for comment clustering.

**Why hybrid intent classification?**
No labeled data = can't fine-tune. Rule-based handles high-confidence patterns
instantly (~0ms). Embedding similarity handles paraphrases. Zero-shot BART
handles everything else. After collecting ~500 labeled examples, replace with
a fine-tuned DistilBERT for 10x speed improvement.

**Why no LLM for insights?**
Keeps cost at zero and eliminates API dependency for the MVP. The InsightEngine
interface is designed to be LLM-pluggable — see notebook 06 for instructions.

---

## Upgrading to LLM-Powered Insights

In `src/insights/insight_engine.py`, the `_recommend_action()` method is the
primary upgrade point. See notebook 06 for a drop-in GPT-4o/Groq implementation.

---

## Data Flow

```
YouTube API / Synthetic
        ↓
comments_raw.parquet
        ↓ (cleaner.py)
comments_clean.parquet
        ↓ (encoder.py + cluster_engine.py)
comments_clustered.parquet
        ↓ (sentiment_engine.py + intent_classifier.py)
comments_annotated.parquet
        ↓ (trend_detector.py)
trend_*.parquet
        ↓ (insight_engine.py)
strategic_report.md / .json
        ↓ (07_dashboard.ipynb)
Gradio Dashboard
```

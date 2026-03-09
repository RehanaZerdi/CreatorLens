"""
sentiment/sentiment_engine.py

Sentiment classification using a fine-tuned RoBERTa model.

Model: cardiffnlp/twitter-roberta-base-sentiment-latest
- Trained on 198M tweets — good fit for YouTube comments (short, informal)
- Labels: negative, neutral, positive
- Handles emojis, slang, abbreviations
- 125M params — fast inference, T4 handles 500 comments/sec

Alternatives:
- distilbert-base-uncased-finetuned-sst-2: binary only, faster, English only
- xlm-roberta-base: multilingual, heavier
- VADER: no model needed, rule-based, works for English only

Emotion mapping:
We add a coarse emotion signal on top of sentiment using keyword rules
(fast, no extra model needed). More accurate emotion detection would require
a GoEmotions model but that's overkill for MVP.
"""

import logging
from typing import List

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.utils.logger import get_logger

logger = get_logger("Sentiment")


# Emotion keywords (additive on top of sentiment classifier)
_EMOTION_KEYWORDS = {
    "frustration":  ["frustrated", "stuck", "confused", "hate", "worst", "terrible",
                     "fail", "useless", "waste", "quit", "hopeless", "crying"],
    "excitement":   ["amazing", "awesome", "love", "great", "best", "fire", "wow",
                     "finally", "changed", "gold", "brilliant", "excellent"],
    "confusion":    ["confused", "don't understand", "not clear", "what is",
                     "how to", "idk", "don't know", "unclear", "help"],
    "satisfaction": ["thank", "helpful", "understood", "clear", "solved",
                     "learned", "makes sense", "got it"],
    "anxiety":      ["worried", "scared", "nervous", "afraid", "panic", "stress",
                     "anxiety", "unsure", "uncertain"],
}


class SentimentEngine:
    """
    Batch sentiment inference + emotion signal extraction.
    """

    def __init__(self, config: dict):
        self.cfg = config.get("sentiment", {})
        self.model_name = self.cfg.get(
            "model_name", "cardiffnlp/twitter-roberta-base-sentiment-latest"
        )
        self.batch_size = self.cfg.get("batch_size", 32)
        self.confidence_threshold = self.cfg.get("confidence_threshold", 0.5)
        self._pipeline = None

    @property
    def pipeline(self):
        if self._pipeline is None:
            from transformers import pipeline
            import torch
            device = 0 if torch.cuda.is_available() else -1
            logger.info(f"Loading sentiment model '{self.model_name}'...")
            self._pipeline = pipeline(
                "text-classification",
                model=self.model_name,
                tokenizer=self.model_name,
                device=device,
                truncation=True,
                max_length=128,
                top_k=None,         # return all class scores
            )
            logger.info("Sentiment model loaded.")
        return self._pipeline

    # ── Public API ──────────────────────────────────────────────────────────────

    def predict(self, df: pd.DataFrame, text_col: str = "cleaned_text") -> pd.DataFrame:
        """
        Adds sentiment columns to DataFrame in-place (returns copy).

        Added columns:
        - sentiment: "positive" | "neutral" | "negative"
        - sentiment_score: float in [-1, 1] (positive=+1, negative=-1, neutral=0)
        - sentiment_confidence: float [0, 1]
        - emotion: primary emotion string
        """
        df = df.copy()
        texts = df[text_col].fillna("").tolist()

        logger.info(f"Running sentiment on {len(texts)} comments...")
        sentiments, scores, confidences = self._batch_predict(texts)

        df["sentiment"] = sentiments
        df["sentiment_confidence"] = confidences
        # Signed score: useful for trending sentiment charts
        df["sentiment_score"] = scores

        # Emotion overlay (rule-based, fast)
        df["emotion"] = df[text_col].apply(self._detect_emotion)

        # Log distribution
        dist = pd.Series(sentiments).value_counts().to_dict()
        logger.info(f"Sentiment distribution: {dist}")

        return df

    def sentiment_over_time(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Aggregates daily average sentiment_score for trend charts.
        Requires 'published_at' and 'sentiment_score' columns.
        """
        if "sentiment_score" not in df.columns:
            raise ValueError("Run predict() before calling sentiment_over_time()")

        df["date"] = df["published_at"].dt.date
        daily = (
            df.groupby("date")["sentiment_score"]
            .agg(["mean", "count", "std"])
            .reset_index()
        )
        daily.columns = ["date", "avg_sentiment", "comment_count", "sentiment_std"]
        daily["rolling_7d"] = daily["avg_sentiment"].rolling(7, min_periods=1).mean()
        return daily

    # ── Private ─────────────────────────────────────────────────────────────────

    def _batch_predict(self, texts: List[str]):
        sentiments, scores, confidences = [], [], []

        for i in tqdm(range(0, len(texts), self.batch_size), desc="Sentiment"):
            batch = texts[i: i + self.batch_size]
            # Replace empty strings — model errors on empty input
            batch = [t if t.strip() else "." for t in batch]
            try:
                results = self.pipeline(batch)
            except Exception as e:
                logger.warning(f"Batch {i} failed: {e}, defaulting to neutral")
                for _ in batch:
                    sentiments.append("neutral")
                    scores.append(0.0)
                    confidences.append(0.0)
                continue

            for result in results:
                # result is a list of {label, score} for all classes
                label_scores = {r["label"].lower(): r["score"] for r in result}
                best_label = max(label_scores, key=label_scores.get)
                best_score = label_scores[best_label]

                # Normalize label (model uses "positive", "negative", "neutral")
                if "pos" in best_label:
                    label = "positive"
                    signed = best_score
                elif "neg" in best_label:
                    label = "negative"
                    signed = -best_score
                else:
                    label = "neutral"
                    signed = 0.0

                # If below confidence threshold, default to neutral
                if best_score < self.confidence_threshold:
                    label = "neutral"
                    signed = 0.0

                sentiments.append(label)
                scores.append(round(signed, 4))
                confidences.append(round(best_score, 4))

        return sentiments, scores, confidences

    def _detect_emotion(self, text: str) -> str:
        """
        Keyword-based emotion detection.
        Returns the emotion with the most keyword matches.
        Falls back to 'neutral' if no match.
        """
        text_lower = text.lower()
        hits = {}
        for emotion, keywords in _EMOTION_KEYWORDS.items():
            count = sum(1 for kw in keywords if kw in text_lower)
            if count > 0:
                hits[emotion] = count

        if not hits:
            return "neutral"
        return max(hits, key=hits.get)

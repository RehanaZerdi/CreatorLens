"""
preprocessing/cleaner.py

Transforms raw ingested comments into clean, feature-rich records.

Pipeline stages:
1. Schema validation
2. Deduplication
3. Length filtering
4. URL / HTML stripping
5. Emoji extraction (keep as signal, don't delete)
6. Unicode normalization (handles Hinglish, Devanagari, mixed scripts)
7. Noise / spam heuristics
8. Engagement feature engineering
9. Time features
10. Comment quality score

Design note:
The cleaner is a pure transform — stateless, no model calls.
Heavy NLP (embeddings, classification) happens downstream.
This keeps preprocessing fast and restartable without GPU.
"""

import re
import unicodedata
import hashlib
import logging
from typing import Optional

import emoji
import numpy as np
import pandas as pd
from langdetect import detect, LangDetectException

from src.utils.logger import get_logger

logger = get_logger("Preprocessor")


# ── Regex patterns compiled once at module load ─────────────────────────────────
_URL_PATTERN = re.compile(r"http\S+|www\.\S+", re.IGNORECASE)
_HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
_MENTION_PATTERN = re.compile(r"@\w+")
_TIMESTAMP_PATTERN = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b")
_EXCESSIVE_PUNCT_PATTERN = re.compile(r"([!?.])\1{2,}")
_WHITESPACE_PATTERN = re.compile(r"\s+")
_NON_PRINTABLE_PATTERN = re.compile(r"[^\x20-\x7E\u0900-\u097F\u0980-\u09FF\u2600-\u27BF\U0001F300-\U0001FAFF]")

# Common spam / bot patterns in YouTube comments
_SPAM_PATTERNS = [
    re.compile(r"sub.*sub", re.IGNORECASE),
    re.compile(r"check.*my.*channel", re.IGNORECASE),
    re.compile(r"first\s*!*$", re.IGNORECASE),
    re.compile(r"^\s*[\d]+\s*$"),  # pure number comments
    re.compile(r"(.)\1{4,}"),      # aaaaa / !!!!!
    re.compile(r"free\s+subscribe", re.IGNORECASE),
]


class CommentCleaner:
    """
    Stateless transformer. Call clean_dataframe() on raw ingestion output.
    """

    def __init__(self, config: dict):
        self.cfg = config.get("preprocessing", {})
        self.min_len = self.cfg.get("min_comment_length", 5)
        self.max_len = self.cfg.get("max_comment_length", 1000)
        self.remove_urls = self.cfg.get("remove_urls", True)
        self.normalize_hinglish = self.cfg.get("normalize_hinglish", True)

    # ── Public API ──────────────────────────────────────────────────────────────

    def clean_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Full cleaning pipeline on a raw comments DataFrame.
        Returns a new DataFrame — does not mutate input.
        """
        logger.info(f"Starting cleaning. Input rows: {len(df)}")
        df = df.copy()

        # 1. Schema validation
        df = self._validate_schema(df)

        # 2. Exact deduplication on comment_id, then text hash
        df = self._deduplicate(df)
        logger.info(f"After dedup: {len(df)}")

        # 3. Null / empty drop
        df = df[df["text"].notna() & (df["text"].str.strip() != "")]
        logger.info(f"After null drop: {len(df)}")

        # 4. Spam filter
        df = self._flag_spam(df)

        # 5. Text cleaning (creates cleaned_text, keeps original text)
        df["cleaned_text"] = df["text"].apply(self._clean_text)

        # 6. Length filter on cleaned text
        df["char_count"] = df["cleaned_text"].str.len()
        df["word_count"] = df["cleaned_text"].str.split().str.len()
        df = df[
            (df["char_count"] >= self.min_len) &
            (df["char_count"] <= self.max_len)
        ]
        logger.info(f"After length filter: {len(df)}")

        # 7. Feature engineering
        df = self._extract_emoji_features(df)
        df = self._detect_language(df)
        df = self._engineer_engagement_features(df)
        df = self._engineer_time_features(df)
        df = self._compute_quality_score(df)

        logger.info(f"Cleaning complete. Output rows: {len(df)}")
        return df.reset_index(drop=True)

    # ── Cleaning steps ──────────────────────────────────────────────────────────

    def _validate_schema(self, df: pd.DataFrame) -> pd.DataFrame:
        required = ["comment_id", "text", "likes", "published_at"]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        # Coerce types
        df["likes"] = pd.to_numeric(df["likes"], errors="coerce").fillna(0).astype(int)
        df["reply_count"] = pd.to_numeric(df.get("reply_count", 0), errors="coerce").fillna(0).astype(int)
        df["published_at"] = pd.to_datetime(df["published_at"], errors="coerce", utc=True)
        df["text"] = df["text"].astype(str)
        return df

    def _deduplicate(self, df: pd.DataFrame) -> pd.DataFrame:
        # First: exact comment_id dedup
        df = df.drop_duplicates(subset=["comment_id"])
        # Second: text hash dedup (catches same comment from different videos)
        df["_text_hash"] = df["text"].apply(
            lambda x: hashlib.md5(x.strip().lower().encode()).hexdigest()
        )
        df = df.drop_duplicates(subset=["_text_hash"]).drop(columns=["_text_hash"])
        return df

    def _flag_spam(self, df: pd.DataFrame) -> pd.DataFrame:
        def is_spam(text: str) -> bool:
            for pattern in _SPAM_PATTERNS:
                if pattern.search(text):
                    return True
            return False

        df["is_spam"] = df["text"].apply(is_spam)
        n_spam = df["is_spam"].sum()
        logger.info(f"Flagged {n_spam} spam comments ({100*n_spam/len(df):.1f}%)")
        # Keep spam flagged but don't drop — let downstream decide
        return df

    def _clean_text(self, text: str) -> str:
        # Remove HTML tags
        text = _HTML_TAG_PATTERN.sub(" ", text)

        # Optionally remove URLs (keep flag, still strip from text)
        if self.remove_urls:
            text = _URL_PATTERN.sub(" ", text)

        # Remove @mentions (not useful for semantic analysis)
        text = _MENTION_PATTERN.sub(" ", text)

        # Normalize excessive punctuation: !!! → !
        text = _EXCESSIVE_PUNCT_PATTERN.sub(r"\1", text)

        # Unicode normalize: compose accented chars
        text = unicodedata.normalize("NFC", text)

        # Remove non-printable / control chars
        # Keep: ASCII printable, Devanagari, Bengali, common emoji blocks
        text = _NON_PRINTABLE_PATTERN.sub(" ", text)

        # Collapse whitespace
        text = _WHITESPACE_PATTERN.sub(" ", text).strip()

        return text

    def _extract_emoji_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract emoji as structured signals before any stripping.
        Emojis carry strong emotional signal (🔥 ≈ enthusiasm, 😭 ≈ frustration).
        """
        def extract_emojis(text: str) -> list:
            return [e["emoji"] for e in emoji.emoji_list(text)]

        emoji_lists = df["text"].apply(extract_emojis)
        df["emoji_list"] = emoji_lists.apply(lambda x: " ".join(x) if x else "")
        df["emoji_count"] = emoji_lists.apply(len)
        df["has_fire_emoji"] = df["emoji_list"].str.contains("🔥", na=False)
        df["has_cry_emoji"] = df["emoji_list"].str.contains("😭|😢|💔", na=False)
        df["has_heart_emoji"] = df["emoji_list"].str.contains("❤|💯|🙏", na=False)

        # Remove emojis from cleaned_text AFTER extraction
        df["cleaned_text"] = df["cleaned_text"].apply(
            lambda t: emoji.replace_emoji(t, replace=" ").strip()
        )
        df["cleaned_text"] = df["cleaned_text"].apply(
            lambda t: _WHITESPACE_PATTERN.sub(" ", t).strip()
        )
        return df

    def _detect_language(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Language detection using langdetect.
        Hinglish typically detects as 'hi' or 'en' — both are valid.
        Short comments often fail detection; default to 'unknown'.
        Note: This is the slowest step; consider batching for large datasets.
        """
        def safe_detect(text: str) -> str:
            try:
                if len(text.split()) < 3:
                    return "unknown"
                return detect(text)
            except LangDetectException:
                return "unknown"

        logger.info("Detecting languages (may take ~30s for large datasets)...")
        df["language"] = df["cleaned_text"].apply(safe_detect)

        lang_dist = df["language"].value_counts().head(5).to_dict()
        logger.info(f"Language distribution (top 5): {lang_dist}")
        return df

    def _engineer_engagement_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Engagement features are important for downstream weighting:
        - High-like comments represent opinions many people share.
        - High reply_count indicates a controversial or important comment.
        """
        df["log_likes"] = np.log1p(df["likes"])
        df["log_replies"] = np.log1p(df["reply_count"])

        # Engagement score: normalized combination
        max_likes = df["likes"].max() if df["likes"].max() > 0 else 1
        max_replies = df["reply_count"].max() if df["reply_count"].max() > 0 else 1
        df["engagement_score"] = (
            0.7 * (df["likes"] / max_likes) +
            0.3 * (df["reply_count"] / max_replies)
        )
        return df

    def _engineer_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Time features for trend detection downstream."""
        now = pd.Timestamp.now(tz="UTC")
        df["days_ago"] = (now - df["published_at"]).dt.days
        df["week_number"] = df["published_at"].dt.isocalendar().week.astype(int)
        df["month"] = df["published_at"].dt.month
        df["year"] = df["published_at"].dt.year
        df["day_of_week"] = df["published_at"].dt.dayofweek
        df["is_recent"] = df["days_ago"] <= 30
        return df

    def _compute_quality_score(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Heuristic quality score [0, 1].
        Higher = more useful for analysis.
        Combines:
        - Length (short comments are less informative)
        - Engagement
        - Not spam
        - Not emoji-only
        """
        length_score = np.clip(df["word_count"] / 15.0, 0, 1)
        engagement_score = df["engagement_score"]
        spam_penalty = df["is_spam"].astype(float) * -0.5
        emoji_only_penalty = (df["emoji_count"] > 0) & (df["word_count"] <= 2)
        emoji_penalty = emoji_only_penalty.astype(float) * -0.3

        df["quality_score"] = np.clip(
            0.5 * length_score +
            0.3 * engagement_score +
            spam_penalty +
            emoji_penalty,
            0, 1
        )
        return df

    # ── Stats ────────────────────────────────────────────────────────────────────

    def cleaning_report(self, raw_df: pd.DataFrame, clean_df: pd.DataFrame) -> dict:
        """Returns a summary dict you can log or display in a notebook."""
        return {
            "raw_count": len(raw_df),
            "clean_count": len(clean_df),
            "drop_rate_pct": round(100 * (1 - len(clean_df) / max(len(raw_df), 1)), 2),
            "spam_count": int(clean_df["is_spam"].sum()),
            "languages": clean_df["language"].value_counts().to_dict(),
            "avg_word_count": round(clean_df["word_count"].mean(), 2),
            "avg_quality_score": round(clean_df["quality_score"].mean(), 3),
            "emoji_comments_pct": round(
                100 * (clean_df["emoji_count"] > 0).mean(), 2
            ),
        }

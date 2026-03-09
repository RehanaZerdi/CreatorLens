"""
ingestion/youtube_client.py

YouTube Data API v3 ingestion pipeline.

Design decisions:
- Stateless client: no DB writes here, returns DataFrames.
  Persistence is the notebook's responsibility.
- Retry with exponential backoff for transient 503s and quota resets.
- Synthetic data generator for offline dev / CI — avoids wasting 10k daily quota.
- Schema is fixed at ingestion time; downstream modules assume these exact columns.

API quota note:
  commentThreads.list = 1 unit per call, 100 comments per call.
  500 comments = 5 units. Channel-level (20 videos x 500) = 100 units.
  Free tier = 10,000 units/day. You won't hit quota in dev.
"""

import time
import logging
import numpy as np
import pandas as pd
from datetime import datetime, timezone
from typing import Optional

from src.utils.logger import get_logger

logger = get_logger("Ingestion")


# ── Raw schema ─────────────────────────────────────────────────────────────────
# Downstream modules depend on these exact column names.
RAW_SCHEMA = [
    "comment_id",
    "video_id",
    "text",
    "author",
    "likes",
    "reply_count",
    "published_at",
    "updated_at",
    "ingested_at",
]


class YouTubeClient:
    """
    Thin wrapper around YouTube Data API v3.
    Handles pagination, retries, and basic schema enforcement.
    """

    def __init__(self, api_key: str, retry_attempts: int = 3, retry_backoff: int = 2):
        try:
            from googleapiclient.discovery import build
            from googleapiclient.errors import HttpError
            self._HttpError = HttpError
        except ImportError:
            raise ImportError(
                "google-api-python-client not installed. "
                "Run: pip install google-api-python-client"
            )

        from googleapiclient.discovery import build
        self.youtube = build("youtube", "v3", developerKey=api_key)
        self.retry_attempts = retry_attempts
        self.retry_backoff = retry_backoff

    # ── Public API ──────────────────────────────────────────────────────────────

    def fetch_video_comments(
        self,
        video_id: str,
        max_comments: int = 500,
        order: str = "relevance",
    ) -> pd.DataFrame:
        """
        Fetches top-level comments for a single video with pagination.

        Args:
            video_id: YouTube video ID (11-char string after ?v=)
            max_comments: Hard cap. API paginates 100/call.
            order: "relevance" (default) or "time" (newest first).
                   Use "time" for trend detection use cases.

        Returns:
            DataFrame with RAW_SCHEMA columns.
        """
        comments = []
        next_page_token = None

        while len(comments) < max_comments:
            batch_size = min(100, max_comments - len(comments))
            response = self._call_with_retry(
                self.youtube.commentThreads().list(
                    part="snippet",
                    videoId=video_id,
                    maxResults=batch_size,
                    order=order,
                    pageToken=next_page_token,
                    textFormat="plainText",
                )
            )
            if response is None:
                break

            for item in response.get("items", []):
                top = item["snippet"]["topLevelComment"]["snippet"]
                comments.append({
                    "comment_id": item["snippet"]["topLevelComment"]["id"],
                    "video_id": video_id,
                    "text": top.get("textDisplay", ""),
                    "author": top.get("authorDisplayName", ""),
                    "likes": top.get("likeCount", 0),
                    "reply_count": item["snippet"].get("totalReplyCount", 0),
                    "published_at": top.get("publishedAt", ""),
                    "updated_at": top.get("updatedAt", ""),
                    "ingested_at": datetime.now(timezone.utc).isoformat(),
                })

            next_page_token = response.get("nextPageToken")
            if not next_page_token:
                break
            time.sleep(0.1)

        df = self._to_dataframe(comments)
        logger.info(f"video={video_id} | fetched={len(df)} comments")
        return df

    def fetch_channel_comments(
        self,
        channel_id: str,
        max_videos: int = 20,
        max_comments_per_video: int = 200,
    ) -> pd.DataFrame:
        """
        Enumerates recent uploads for a channel and collects comments across all.

        Strategy: uploads playlist → video IDs → parallel comment fetch.
        Not doing true parallel here to avoid quota bursts; sequential with 0.5s sleep.
        """
        uploads_playlist = self._get_uploads_playlist(channel_id)
        if uploads_playlist is None:
            raise ValueError(f"Channel '{channel_id}' not found or has no uploads.")

        video_ids = self._get_playlist_video_ids(uploads_playlist, max_videos)
        logger.info(f"channel={channel_id} | found {len(video_ids)} videos")

        frames = []
        for vid in video_ids:
            df = self.fetch_video_comments(vid, max_comments=max_comments_per_video)
            frames.append(df)
            time.sleep(0.5)

        if not frames:
            return pd.DataFrame(columns=RAW_SCHEMA)

        result = pd.concat(frames, ignore_index=True)
        result = result.drop_duplicates(subset=["comment_id"])
        logger.info(f"Total unique comments: {len(result)}")
        return result

    # ── Private helpers ─────────────────────────────────────────────────────────

    def _call_with_retry(self, request):
        """Executes a built API request with exponential backoff."""
        for attempt in range(self.retry_attempts):
            try:
                return request.execute()
            except self._HttpError as e:
                if e.resp.status in (403, 400):
                    # Quota exceeded or bad request — don't retry
                    logger.error(f"API error (no retry): {e}")
                    return None
                wait = self.retry_backoff ** attempt
                logger.warning(f"Transient error (attempt {attempt+1}), retrying in {wait}s: {e}")
                time.sleep(wait)
        logger.error("All retry attempts exhausted.")
        return None

    def _get_uploads_playlist(self, channel_id: str) -> Optional[str]:
        resp = self._call_with_retry(
            self.youtube.channels().list(
                part="contentDetails",
                id=channel_id,
            )
        )
        if resp and resp.get("items"):
            return resp["items"][0]["contentDetails"]["relatedPlaylists"]["uploads"]
        return None

    def _get_playlist_video_ids(self, playlist_id: str, max_videos: int) -> list:
        video_ids = []
        next_page = None
        while len(video_ids) < max_videos:
            resp = self._call_with_retry(
                self.youtube.playlistItems().list(
                    part="contentDetails",
                    playlistId=playlist_id,
                    maxResults=min(50, max_videos - len(video_ids)),
                    pageToken=next_page,
                )
            )
            if resp is None:
                break
            for item in resp.get("items", []):
                video_ids.append(item["contentDetails"]["videoId"])
            next_page = resp.get("nextPageToken")
            if not next_page:
                break
        return video_ids

    def _to_dataframe(self, comments: list) -> pd.DataFrame:
        df = pd.DataFrame(comments, columns=RAW_SCHEMA) if comments else pd.DataFrame(columns=RAW_SCHEMA)
        if not df.empty:
            df["published_at"] = pd.to_datetime(df["published_at"], errors="coerce", utc=True)
            df["updated_at"] = pd.to_datetime(df["updated_at"], errors="coerce", utc=True)
            df["likes"] = df["likes"].fillna(0).astype(int)
            df["reply_count"] = df["reply_count"].fillna(0).astype(int)
        return df


# ── Synthetic data generator ────────────────────────────────────────────────────

def generate_synthetic_comments(n: int = 1000, seed: int = 42) -> pd.DataFrame:
    """
    Generates realistic synthetic YouTube comments for offline development.

    Intentionally includes:
    - Hinglish mixing
    - Emojis
    - Spelling noise
    - Multiple intent categories
    - Temporal spread (last 6 months)
    - Engagement variation (likes, reply_count)

    This is your go-to when you don't have an API key or want deterministic tests.
    """
    np.random.seed(seed)

    templates = {
        "career_confusion": [
            "I'm confused about whether to learn {t1} or {t2} first",
            "Should I learn {t1} before applying for jobs?",
            "I'm a fresher, where do I start with {t1}?",
            "How much {t1} is required for data science roles?",
            "Is {t1} still relevant in 2024?",
            "Bhai {t1} seekhna chahiye ya nahi?",
            "{t1} ke baad {t2} karega toh job milega kya?",
            "Confused between {t1} and {t2} for ML roles",
        ],
        "course_demand": [
            "Please make a full course on {t1}",
            "Can you do a deep dive series on {t1}?",
            "{t1} ka complete course kab aayega?",
            "Need a project-based course on {t1}",
            "When will you release the {t1} course?",
            "Bhai {t1} pe playlist bana do",
            "A course on {t1} from basics to advanced would be great",
            "Please do hands-on {t1} projects",
        ],
        "hardware_constraint": [
            "My laptop has only 8GB RAM, can I still do {t1}?",
            "GPU nahi hai toh kaise karunga {t1}?",
            "Best free cloud GPU for training {t1} models?",
            "Is Colab enough to practice {t1}?",
            "Low-end PC pe {t1} kaise chalayein?",
            "Can I run {t1} on M1 Mac?",
            "No dedicated GPU, is {t1} still possible?",
        ],
        "positive_feedback": [
            "This is the best {t1} explanation I've seen!",
            "Finally understood {t1} after watching this",
            "Your {t1} videos are gold, keep going!",
            "Bahut acha samjhaya {t1} 🔥",
            "This video changed how I think about {t1}",
            "Subscribed just because of this {t1} video",
            "{t1} concept cleared in 10 minutes, amazing!",
            "No one explains {t1} better than you 💯",
        ],
        "frustration": [
            "I've watched 10 videos and still don't get {t1}",
            "{t1} is so confusing, nobody explains it properly",
            "Why is {t1} so hard to understand?",
            "Frustrated with {t1}, thinking of quitting",
            "No job after learning {t1} for 6 months 😭",
            "Been stuck on {t1} for weeks",
            "Every resource on {t1} assumes prior knowledge",
            "{t1} tutorials are all theory, no real projects",
        ],
        "purchase_signal": [
            "Is your {t1} course worth buying?",
            "Price for the {t1} bootcamp?",
            "I want to buy the {t1} course, any discount?",
            "Comparing your {t1} course vs Udemy",
            "Will this {t1} course get me a job?",
            "Coupon code for {t1} course?",
            "Is {t1} course available in Hindi?",
            "Bought your {t2} course, planning to buy {t1} next",
        ],
        "content_request": [
            "Can you make a video on {t1}?",
            "Please cover {t1} next",
            "{t1} pe video chahiye bhai",
            "Make a roadmap video for {t1}",
            "Real project using {t1} please",
            "End-to-end project on {t1} would be amazing",
            "Cover {t1} with {t2} integration please",
            "Missing a video on {t1} deployment",
        ],
        "comparison": [
            "{t1} vs {t2} – which is better?",
            "Why {t1} over {t2}?",
            "Is {t1} dying because of {t2}?",
            "{t1} aur {t2} mein se kya seekhein?",
            "For production use, {t1} or {t2}?",
            "Job market: {t1} vs {t2} demand?",
        ],
        "roadmap_request": [
            "What's the roadmap to learn {t1} in 2024?",
            "{t1} roadmap for beginners please",
            "How long to master {t1}?",
            "Step by step guide for {t1} 0 to job",
            "Which order: {t1} then {t2} or reverse?",
        ],
    }

    topics = [
        "Python", "Machine Learning", "Deep Learning", "LLMs", "RAG",
        "MLOps", "Data Engineering", "SQL", "Spark", "Kubernetes",
        "Docker", "FastAPI", "PyTorch", "TensorFlow", "Hugging Face",
        "LangChain", "Vector DBs", "Feature Engineering", "System Design", "DSA",
        "Transformers", "BERT", "Computer Vision", "NLP", "Reinforcement Learning",
    ]

    intents = list(templates.keys())
    intent_weights = [0.12, 0.18, 0.10, 0.14, 0.12, 0.08, 0.10, 0.08, 0.08]
    assert abs(sum(intent_weights) - 1.0) < 1e-6

    noise_suffixes = [
        "", "", "", "",  # most comments are clean
        " 🔥", " 👍", " 😭", " 🙏", " ❤️",
        " please bhai", " kindly reply", " sir please",
        " anyone?", " help needed",
    ]

    base_date = pd.Timestamp("2024-01-01", tz="UTC")
    rows = []

    for i in range(n):
        intent = np.random.choice(intents, p=intent_weights)
        template = np.random.choice(templates[intent])
        t1 = np.random.choice(topics)
        t2 = np.random.choice([t for t in topics if t != t1])

        text = template.replace("{t1}", t1).replace("{t2}", t2)
        text += np.random.choice(noise_suffixes)

        # Temporal: uniform spread over 180 days with recency bias
        days_offset = int(np.random.beta(2, 1) * 180)
        pub_ts = base_date + pd.Timedelta(days=days_offset)

        rows.append({
            "comment_id": f"synthetic_{i:06d}",
            "video_id": f"vid_{np.random.randint(1, 11):03d}",
            "text": text,
            "author": f"user_{np.random.randint(1, 500)}",
            "likes": int(np.random.exponential(3)),
            "reply_count": int(np.random.exponential(0.5)),
            "published_at": pub_ts,
            "updated_at": pub_ts,
            "ingested_at": pd.Timestamp.now(tz="UTC").isoformat(),
            # Ground truth label — available in synthetic, not in real data
            "_true_intent": intent,
        })

    df = pd.DataFrame(rows)
    logger.info(f"Generated {len(df)} synthetic comments across {df['video_id'].nunique()} videos")
    return df

"""
trends/trend_detector.py

Detects emerging topics, demand surges, and content gaps over time.

Approach:
1. Time-bucket comments into weekly windows
2. Compute per-topic mention velocity (count per window)
3. Calculate growth rate: (current_week - prev_week) / prev_week
4. Rank by growth rate and absolute volume
5. Surface emerging topics crossing the threshold

This is intentionally simple — no ML, just time series analysis.
Production upgrade path: add Prophet or statsmodels seasonal decomposition
for better detrending, but that's overkill for YouTube comment volumes.

Opportunity types detected:
- Rising topic: growing faster than average
- Demand surge: sudden spike in course/content requests
- Frustration spike: increasing negative sentiment on a topic
- Content gap: high demand + low positive feedback (underserved audience)
"""

import logging
from typing import Optional

import numpy as np
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger("TrendDetector")


class TrendDetector:
    """
    Detects trending topics and opportunities from time-annotated comments.
    Requires that sentiment and intent classification have already been run.
    """

    def __init__(self, config: dict):
        self.cfg = config.get("trends", {})
        self.window_days = self.cfg.get("window_days", 30)
        self.min_mentions = self.cfg.get("min_mentions_for_trend", 3)
        self.growth_threshold = self.cfg.get("growth_rate_threshold", 0.2)
        self.top_n = self.cfg.get("top_n_trends", 20)
        self.smoothing_window = self.cfg.get("smoothing_window", 7)

    # ── Public API ──────────────────────────────────────────────────────────────

    def detect(self, df: pd.DataFrame) -> dict:
        """
        Main entry point. Returns a dict of trend reports.

        Required columns: published_at, cluster_id, predicted_intent,
                          sentiment, engagement_score.
        Optional but enriching: cluster_keywords (from cluster summary).

        Returns dict with keys:
        - rising_topics: DataFrame of clusters growing fastest
        - demand_surge: high content_request / course_demand growth
        - frustration_spike: clusters with worsening sentiment
        - content_gaps: high demand, low positive ratio
        - weekly_volume: time series of comment volume
        - topic_heatmap: (week × cluster_id) pivot table of counts
        """
        self._validate(df)

        results = {
            "rising_topics": self._rising_topics(df),
            "demand_surge": self._demand_surge(df),
            "frustration_spike": self._frustration_spike(df),
            "content_gaps": self._content_gaps(df),
            "weekly_volume": self._weekly_volume(df),
            "topic_heatmap": self._topic_heatmap(df),
            "intent_over_time": self._intent_over_time(df),
        }

        logger.info(f"Trend detection complete.")
        for key, val in results.items():
            if isinstance(val, pd.DataFrame):
                logger.info(f"  {key}: {len(val)} rows")
        return results

    # ── Individual detectors ─────────────────────────────────────────────────────

    def _rising_topics(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clusters with highest week-over-week growth in the last 30 days.
        """
        recent = self._last_n_days(df, self.window_days * 2)
        if recent.empty:
            return pd.DataFrame()

        recent = recent[recent["cluster_id"] != -1].copy()
        recent["week"] = recent["published_at"].dt.isocalendar().week.astype(int)
        recent["year"] = recent["published_at"].dt.year
        recent["year_week"] = recent["year"].astype(str) + "-W" + recent["week"].astype(str).str.zfill(2)

        # Count mentions per (cluster, week)
        weekly = (
            recent.groupby(["cluster_id", "year_week"])
            .size()
            .reset_index(name="count")
        )

        # Get all weeks sorted
        all_weeks = sorted(weekly["year_week"].unique())
        if len(all_weeks) < 2:
            return weekly.nlargest(self.top_n, "count")

        # Compare last window vs prior window
        midpoint = len(all_weeks) // 2
        recent_weeks = set(all_weeks[midpoint:])
        prior_weeks = set(all_weeks[:midpoint])

        def week_count(grp, weeks):
            return grp[grp["year_week"].isin(weeks)]["count"].sum()

        growth_rows = []
        for cid, grp in weekly.groupby("cluster_id"):
            r = week_count(grp, recent_weeks)
            p = week_count(grp, prior_weeks)
            if p == 0 and r == 0:
                continue
            growth_rate = (r - p) / max(p, 1)
            growth_rows.append({
                "cluster_id": cid,
                "recent_mentions": int(r),
                "prior_mentions": int(p),
                "growth_rate": round(growth_rate, 4),
                "is_rising": growth_rate >= self.growth_threshold and r >= self.min_mentions,
            })

        if not growth_rows:
            return pd.DataFrame()

        result = pd.DataFrame(growth_rows)
        result = result[result["is_rising"]].sort_values("growth_rate", ascending=False)
        return result.head(self.top_n).reset_index(drop=True)

    def _demand_surge(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Comments with course_demand or content_request intent, growing week-over-week.
        """
        demand_intents = {"course_demand", "content_request", "roadmap_request"}
        demand_df = df[df["predicted_intent"].isin(demand_intents)].copy()

        if demand_df.empty:
            return pd.DataFrame()

        demand_df["week"] = demand_df["published_at"].dt.to_period("W").astype(str)
        weekly = demand_df.groupby(["week", "predicted_intent"]).size().reset_index(name="count")
        weekly = weekly.sort_values("week")

        # Rolling growth
        result_rows = []
        for intent, grp in weekly.groupby("predicted_intent"):
            grp = grp.sort_values("week").reset_index(drop=True)
            grp["rolling_avg"] = grp["count"].rolling(2, min_periods=1).mean()
            grp["growth"] = grp["count"].pct_change().fillna(0)
            for _, row in grp.iterrows():
                result_rows.append({
                    "week": row["week"],
                    "intent": intent,
                    "count": int(row["count"]),
                    "growth_pct": round(row["growth"] * 100, 2),
                })

        if not result_rows:
            return pd.DataFrame()

        result = pd.DataFrame(result_rows)
        return result.sort_values(["week", "growth_pct"], ascending=[False, False])

    def _frustration_spike(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clusters where negative sentiment ratio is increasing.
        These are your highest-risk retention signals.
        """
        if "sentiment" not in df.columns:
            logger.warning("sentiment column missing, skipping frustration_spike")
            return pd.DataFrame()

        valid = df[df["cluster_id"] != -1].copy()
        valid["week"] = valid["published_at"].dt.to_period("W").astype(str)
        valid["is_negative"] = (valid["sentiment"] == "negative").astype(int)

        agg = (
            valid.groupby(["cluster_id", "week"])
            .agg(total=("is_negative", "count"), neg_count=("is_negative", "sum"))
            .reset_index()
        )
        agg["neg_ratio"] = agg["neg_count"] / agg["total"].clip(lower=1)

        # Find clusters with rising neg_ratio
        spikes = []
        for cid, grp in agg.groupby("cluster_id"):
            grp = grp.sort_values("week")
            if len(grp) < 2:
                continue
            early_neg = grp.head(len(grp) // 2)["neg_ratio"].mean()
            late_neg = grp.tail(len(grp) // 2)["neg_ratio"].mean()
            delta = late_neg - early_neg
            if delta > 0.1 and late_neg > 0.3:
                spikes.append({
                    "cluster_id": cid,
                    "early_neg_ratio": round(early_neg, 3),
                    "late_neg_ratio": round(late_neg, 3),
                    "delta": round(delta, 3),
                    "total_comments": int(grp["total"].sum()),
                })

        if not spikes:
            return pd.DataFrame()

        return pd.DataFrame(spikes).sort_values("delta", ascending=False).reset_index(drop=True)

    def _content_gaps(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        High demand + low satisfaction = underserved content area.
        This is the highest-value insight for creators.
        """
        demand_intents = {"course_demand", "content_request", "roadmap_request"}
        valid = df[df["cluster_id"] != -1].copy()

        if "sentiment" not in valid.columns or "predicted_intent" not in valid.columns:
            return pd.DataFrame()

        cluster_stats = (
            valid.groupby("cluster_id")
            .agg(
                total=("cluster_id", "count"),
                demand_count=("predicted_intent", lambda x: x.isin(demand_intents).sum()),
                positive_count=("sentiment", lambda x: (x == "positive").sum()),
                negative_count=("sentiment", lambda x: (x == "negative").sum()),
            )
            .reset_index()
        )

        cluster_stats["demand_ratio"] = cluster_stats["demand_count"] / cluster_stats["total"].clip(lower=1)
        cluster_stats["satisfaction_ratio"] = cluster_stats["positive_count"] / cluster_stats["total"].clip(lower=1)
        cluster_stats["gap_score"] = cluster_stats["demand_ratio"] - cluster_stats["satisfaction_ratio"]

        # High demand, low satisfaction = content gap
        gaps = cluster_stats[
            (cluster_stats["demand_ratio"] > 0.2) &
            (cluster_stats["satisfaction_ratio"] < 0.4) &
            (cluster_stats["total"] >= self.min_mentions)
        ].sort_values("gap_score", ascending=False)

        return gaps.head(self.top_n).reset_index(drop=True)

    def _weekly_volume(self, df: pd.DataFrame) -> pd.DataFrame:
        """Total comment volume by week with rolling average."""
        df = df.copy()
        df["week"] = df["published_at"].dt.to_period("W").astype(str)
        weekly = df.groupby("week").size().reset_index(name="comment_count")
        weekly = weekly.sort_values("week").reset_index(drop=True)
        weekly["rolling_avg"] = weekly["comment_count"].rolling(4, min_periods=1).mean().round(2)
        return weekly

    def _topic_heatmap(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Returns a pivot table: rows = cluster_id, columns = week, values = count.
        Used for the dashboard heatmap visualization.
        """
        valid = df[df["cluster_id"] != -1].copy()
        if valid.empty:
            return pd.DataFrame()

        valid["week"] = valid["published_at"].dt.to_period("W").astype(str)
        counts = valid.groupby(["cluster_id", "week"]).size().reset_index(name="count")
        pivot = counts.pivot(index="cluster_id", columns="week", values="count").fillna(0)
        return pivot

    def _intent_over_time(self, df: pd.DataFrame) -> pd.DataFrame:
        """Weekly breakdown of intent distribution."""
        if "predicted_intent" not in df.columns:
            return pd.DataFrame()

        df = df.copy()
        df["week"] = df["published_at"].dt.to_period("W").astype(str)
        weekly = (
            df.groupby(["week", "predicted_intent"])
            .size()
            .reset_index(name="count")
        )
        return weekly.sort_values(["week", "count"], ascending=[True, False])

    # ── Helpers ──────────────────────────────────────────────────────────────────

    def _validate(self, df: pd.DataFrame):
        required = ["published_at", "cluster_id"]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns for trend detection: {missing}")

    def _last_n_days(self, df: pd.DataFrame, n: int) -> pd.DataFrame:
        cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=n)
        return df[df["published_at"] >= cutoff]

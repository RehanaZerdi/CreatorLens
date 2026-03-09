"""
insights/insight_engine.py

Strategic insight generation without an LLM.

Approach:
- Structured rule engine over cluster stats, sentiment, intent distributions
- TF-IDF cluster naming
- Template-based narrative generation
- JSON/Markdown report output

Why no LLM now:
- Keeps this completely free to run on Colab
- LLM is a drop-in upgrade: same interface, richer prose

Plugging in LLM later:
    Change InsightEngine._generate_cluster_insight() to call
    openai.chat.completions.create() or groq with a prompt built from
    the same structured data. The rest of the pipeline stays the same.
"""

import json
import logging
from datetime import datetime
from typing import Optional

import pandas as pd

from src.utils.logger import get_logger

logger = get_logger("InsightEngine")


class InsightEngine:
    """
    Converts cluster summaries, trends, and sentiment into actionable insights.
    """

    def __init__(self, config: dict):
        self.cfg = config.get("insights", {})
        self.top_clusters = self.cfg.get("top_clusters_for_report", 10)
        self.min_cluster_size = self.cfg.get("min_cluster_size_for_insight", 5)
        self.output_format = self.cfg.get("output_format", "markdown")

    # ── Public API ──────────────────────────────────────────────────────────────

    def generate_report(
        self,
        df: pd.DataFrame,
        cluster_summary: pd.DataFrame,
        trend_results: dict,
    ) -> str:
        """
        Full strategic report.

        Args:
            df: Fully annotated comments DataFrame.
            cluster_summary: Output of ClusterEngine.get_cluster_summary()
            trend_results: Output of TrendDetector.detect()

        Returns:
            Markdown or JSON string report.
        """
        logger.info("Generating strategic insight report...")

        sections = {
            "overview": self._overview_section(df),
            "top_pain_points": self._pain_points_section(df, cluster_summary),
            "content_opportunities": self._opportunities_section(cluster_summary, trend_results),
            "monetization_signals": self._monetization_section(df),
            "audience_sentiment": self._sentiment_section(df),
            "rising_topics": self._rising_topics_section(trend_results),
            "content_gaps": self._content_gaps_section(trend_results),
            "recommendations": self._recommendations_section(df, cluster_summary, trend_results),
        }

        if self.output_format == "json":
            return json.dumps(sections, indent=2, default=str)
        else:
            return self._render_markdown(sections)

    # ── Sections ─────────────────────────────────────────────────────────────────

    def _overview_section(self, df: pd.DataFrame) -> dict:
        total = len(df)
        date_range = None
        if "published_at" in df.columns and df["published_at"].notna().any():
            min_d = df["published_at"].min().strftime("%Y-%m-%d")
            max_d = df["published_at"].max().strftime("%Y-%m-%d")
            date_range = f"{min_d} to {max_d}"

        sentiment_dist = {}
        if "sentiment" in df.columns:
            sentiment_dist = df["sentiment"].value_counts(normalize=True).mul(100).round(1).to_dict()

        intent_dist = {}
        if "predicted_intent" in df.columns:
            intent_dist = df["predicted_intent"].value_counts().head(5).to_dict()

        languages = {}
        if "language" in df.columns:
            languages = df["language"].value_counts().head(5).to_dict()

        return {
            "total_comments": total,
            "date_range": date_range,
            "unique_videos": df["video_id"].nunique() if "video_id" in df.columns else "N/A",
            "avg_quality_score": round(df["quality_score"].mean(), 3) if "quality_score" in df.columns else None,
            "sentiment_distribution_pct": sentiment_dist,
            "top_intents": intent_dist,
            "top_languages": languages,
        }

    def _pain_points_section(
        self,
        df: pd.DataFrame,
        cluster_summary: pd.DataFrame,
    ) -> list:
        pain_intents = {"frustration", "hardware_constraint", "career_confusion"}
        pain_df = df[df["predicted_intent"].isin(pain_intents)] if "predicted_intent" in df.columns else pd.DataFrame()

        pain_points = []
        for _, cluster in cluster_summary.head(self.top_clusters).iterrows():
            if cluster["size"] < self.min_cluster_size:
                continue

            cid = cluster["cluster_id"]
            cluster_comments = df[df["cluster_id"] == cid] if "cluster_id" in df.columns else pd.DataFrame()
            neg_pct = 0.0
            if not cluster_comments.empty and "sentiment" in cluster_comments.columns:
                neg_pct = (cluster_comments["sentiment"] == "negative").mean() * 100

            if neg_pct > 25:
                pain_points.append({
                    "cluster_id": cid,
                    "keywords": cluster.get("keywords", ""),
                    "size": int(cluster["size"]),
                    "negative_pct": round(neg_pct, 1),
                    "representative_comment": cluster["top_comments"][0] if cluster["top_comments"] else "",
                    "severity": "high" if neg_pct > 50 else "medium",
                })

        pain_points.sort(key=lambda x: x["negative_pct"], reverse=True)
        return pain_points

    def _opportunities_section(
        self,
        cluster_summary: pd.DataFrame,
        trend_results: dict,
    ) -> list:
        opportunities = []
        rising = trend_results.get("rising_topics", pd.DataFrame())
        if rising.empty:
            return opportunities

        rising_ids = set(rising["cluster_id"].tolist()) if not rising.empty else set()

        for _, cluster in cluster_summary.iterrows():
            if cluster["size"] < self.min_cluster_size:
                continue
            cid = cluster["cluster_id"]

            if cid in rising_ids:
                growth_row = rising[rising["cluster_id"] == cid]
                growth_rate = float(growth_row["growth_rate"].iloc[0]) if not growth_row.empty else 0.0
                opportunities.append({
                    "cluster_id": cid,
                    "keywords": cluster.get("keywords", ""),
                    "size": int(cluster["size"]),
                    "growth_rate_pct": round(growth_rate * 100, 1),
                    "opportunity_type": "rising_demand",
                    "recommended_action": self._recommend_action(cluster, growth_rate),
                })

        opportunities.sort(key=lambda x: x["growth_rate_pct"], reverse=True)
        return opportunities

    def _monetization_section(self, df: pd.DataFrame) -> dict:
        if "predicted_intent" not in df.columns:
            return {}

        purchase_df = df[df["predicted_intent"] == "purchase_signal"]
        total = len(df)

        top_purchase_keywords = []
        if not purchase_df.empty and "cleaned_text" in purchase_df.columns:
            from sklearn.feature_extraction.text import TfidfVectorizer
            import numpy as np
            try:
                vec = TfidfVectorizer(max_features=20, stop_words="english")
                tfidf = vec.fit_transform(purchase_df["cleaned_text"].fillna(""))
                scores = np.asarray(tfidf.mean(axis=0)).flatten()
                top_idx = scores.argsort()[::-1][:10]
                top_purchase_keywords = vec.get_feature_names_out()[top_idx].tolist()
            except Exception:
                pass

        return {
            "purchase_signal_count": len(purchase_df),
            "purchase_signal_pct": round(100 * len(purchase_df) / max(total, 1), 2),
            "top_keywords_in_purchase_comments": top_purchase_keywords,
            "high_engagement_purchase_comments": (
                purchase_df.nlargest(3, "engagement_score")["cleaned_text"].tolist()
                if not purchase_df.empty and "engagement_score" in purchase_df.columns
                else []
            ),
        }

    def _sentiment_section(self, df: pd.DataFrame) -> dict:
        if "sentiment" not in df.columns:
            return {}

        sentiment_counts = df["sentiment"].value_counts().to_dict()
        total = len(df)
        sentiment_pct = {k: round(100 * v / total, 1) for k, v in sentiment_counts.items()}

        emotion_dist = {}
        if "emotion" in df.columns:
            emotion_dist = df["emotion"].value_counts().head(5).to_dict()

        avg_score = None
        if "sentiment_score" in df.columns:
            avg_score = round(df["sentiment_score"].mean(), 4)

        # Satisfaction risk: high frustration or negative pct
        risk_flag = sentiment_pct.get("negative", 0) > 30
        frustration_count = int((df.get("emotion", pd.Series()) == "frustration").sum()) if "emotion" in df.columns else 0

        return {
            "sentiment_distribution_pct": sentiment_pct,
            "avg_sentiment_score": avg_score,
            "emotion_distribution": emotion_dist,
            "frustration_comment_count": frustration_count,
            "audience_satisfaction_risk": risk_flag,
        }

    def _rising_topics_section(self, trend_results: dict) -> list:
        rising = trend_results.get("rising_topics", pd.DataFrame())
        if rising.empty:
            return []
        return rising.to_dict(orient="records")

    def _content_gaps_section(self, trend_results: dict) -> list:
        gaps = trend_results.get("content_gaps", pd.DataFrame())
        if gaps.empty:
            return []
        return gaps.to_dict(orient="records")

    def _recommendations_section(
        self,
        df: pd.DataFrame,
        cluster_summary: pd.DataFrame,
        trend_results: dict,
    ) -> list:
        """
        Structured recommendations. Rule-based for now; plug LLM here later.
        """
        recs = []

        # 1. High frustration = immediate content fix needed
        if "emotion" in df.columns:
            frust_pct = (df["emotion"] == "frustration").mean() * 100
            if frust_pct > 15:
                recs.append({
                    "priority": "high",
                    "type": "content_quality",
                    "recommendation": (
                        f"{frust_pct:.1f}% of comments indicate frustration. "
                        "Consider simplifying explanations and adding beginner-friendly supplements."
                    ),
                })

        # 2. Rising topics = content roadmap
        rising = trend_results.get("rising_topics", pd.DataFrame())
        if not rising.empty:
            top_rising_id = rising.iloc[0]["cluster_id"] if not rising.empty else None
            if top_rising_id is not None:
                cluster_row = cluster_summary[cluster_summary["cluster_id"] == top_rising_id]
                if not cluster_row.empty:
                    keywords = cluster_row.iloc[0].get("keywords", "")
                    recs.append({
                        "priority": "high",
                        "type": "content_roadmap",
                        "recommendation": (
                            f"Create dedicated content around: '{keywords}'. "
                            f"This topic is growing {rising.iloc[0]['growth_rate']*100:.0f}% week-over-week."
                        ),
                    })

        # 3. Purchase signals = monetization opportunity
        if "predicted_intent" in df.columns:
            purchase_pct = (df["predicted_intent"] == "purchase_signal").mean() * 100
            if purchase_pct > 5:
                recs.append({
                    "priority": "medium",
                    "type": "monetization",
                    "recommendation": (
                        f"{purchase_pct:.1f}% of comments show purchase intent. "
                        "Consider launching a course or paid resource in the next 30-60 days."
                    ),
                })

        # 4. Content gaps = blue ocean
        gaps = trend_results.get("content_gaps", pd.DataFrame())
        if not gaps.empty:
            recs.append({
                "priority": "medium",
                "type": "content_gap",
                "recommendation": (
                    f"{len(gaps)} underserved topic areas identified. "
                    "High demand + low satisfaction = first-mover advantage."
                ),
            })

        # 5. Hardware constraints = accessible content
        if "predicted_intent" in df.columns:
            hw_count = (df["predicted_intent"] == "hardware_constraint").sum()
            if hw_count > 10:
                recs.append({
                    "priority": "low",
                    "type": "accessibility",
                    "recommendation": (
                        f"{hw_count} comments mention hardware constraints. "
                        "Consider adding a Colab-ready workflow to reduce entry barriers."
                    ),
                })

        return recs

    # ── Rendering ────────────────────────────────────────────────────────────────

    def _render_markdown(self, sections: dict) -> str:
        ov = sections["overview"]
        lines = [
            f"# CreatorLens Strategic Report",
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            "",
            "---",
            "",
            "## Overview",
            f"- **Total Comments Analyzed**: {ov['total_comments']:,}",
            f"- **Date Range**: {ov.get('date_range', 'N/A')}",
            f"- **Unique Videos**: {ov.get('unique_videos', 'N/A')}",
            f"- **Avg Quality Score**: {ov.get('avg_quality_score', 'N/A')}",
            "",
            "**Sentiment Distribution:**",
        ]
        for label, pct in ov.get("sentiment_distribution_pct", {}).items():
            lines.append(f"  - {label.capitalize()}: {pct}%")

        lines += ["", "**Top Intents:**"]
        for intent, count in ov.get("top_intents", {}).items():
            lines.append(f"  - {intent}: {count} comments")

        # Pain Points
        lines += ["", "---", "", "## Audience Pain Points"]
        pain_points = sections.get("top_pain_points", [])
        if pain_points:
            for pp in pain_points:
                lines += [
                    f"### Cluster {pp['cluster_id']} | Severity: {pp['severity'].upper()}",
                    f"**Keywords**: {pp['keywords']}",
                    f"**Size**: {pp['size']} comments | **Negative**: {pp['negative_pct']}%",
                    f"> *\"{pp['representative_comment'][:120]}...\"*",
                    "",
                ]
        else:
            lines.append("No significant pain points detected.")

        # Opportunities
        lines += ["---", "", "## Content Opportunities"]
        for opp in sections.get("content_opportunities", []):
            lines += [
                f"- **{opp['keywords']}** | Growth: +{opp['growth_rate_pct']}%",
                f"  → {opp['recommended_action']}",
            ]
        if not sections.get("content_opportunities"):
            lines.append("Insufficient data for trend-based opportunities.")

        # Monetization
        lines += ["", "---", "", "## Monetization Signals"]
        mono = sections.get("monetization_signals", {})
        if mono:
            lines += [
                f"- Purchase intent comments: **{mono.get('purchase_signal_count', 0)}** "
                f"({mono.get('purchase_signal_pct', 0)}% of total)",
                f"- Top purchase keywords: {', '.join(mono.get('top_keywords_in_purchase_comments', [])[:5])}",
            ]

        # Recommendations
        lines += ["", "---", "", "## Strategic Recommendations"]
        for i, rec in enumerate(sections.get("recommendations", []), 1):
            priority_tag = {"high": "🔴", "medium": "🟡", "low": "🟢"}.get(rec["priority"], "")
            lines.append(f"{i}. {priority_tag} **[{rec['type'].upper()}]** {rec['recommendation']}")

        lines += ["", "---", "", "*Generated by CreatorLens v1.0 — AI Audience Intelligence System*"]
        return "\n".join(lines)

    def _recommend_action(self, cluster_row, growth_rate: float) -> str:
        keywords = cluster_row.get("keywords", "this topic")
        dominant_intent = cluster_row.get("dominant_intent", "")

        if dominant_intent == "course_demand":
            return f"Launch a structured course on '{keywords}' within 30 days."
        elif dominant_intent == "content_request":
            return f"Create a dedicated video series covering '{keywords}'."
        elif dominant_intent == "roadmap_request":
            return f"Publish a beginner-to-advanced roadmap for '{keywords}'."
        elif growth_rate > 0.5:
            return f"Immediate content prioritization recommended for '{keywords}'."
        else:
            return f"Plan 1-2 videos covering '{keywords}' in the next quarter."

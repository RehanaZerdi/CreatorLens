"""
intent/intent_classifier.py

Hybrid intent classification for YouTube comments.

Strategy: hybrid = rules → embedding similarity → zero-shot fallback

Why not just fine-tune a classifier?
- No labeled data available at project start.
- Zero-shot (BART-MNLI) is surprisingly accurate for coarse intents.
- Embedding similarity catches the long-tail that rules miss.
- Rule-based layer is deterministic and fast for high-confidence patterns.

Execution order (for each comment):
1. Rules: if regex/keyword match with high confidence → assign
2. Embedding similarity: compare comment embedding to intent prototype embeddings
   → if cosine sim > threshold → assign
3. Zero-shot BART: full inference as fallback for ambiguous cases
   → expensive, so only called if neither rule nor embedding fires

Cost implication:
- Zero-shot on 1000 comments ≈ 3-5 minutes on T4.
- In production, you'd fine-tune a DistilBERT classifier after collecting
  ~500 labeled examples, reducing latency from 300ms → 15ms per comment.

Intent categories align with business objectives from the spec.
"""

import re
import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.utils.logger import get_logger

logger = get_logger("Intent")


# ── Intent prototypes ───────────────────────────────────────────────────────────
# These seed phrases are embedded to create per-intent centroids.
# Quality of these phrases directly impacts embedding similarity accuracy.

INTENT_PROTOTYPES: Dict[str, List[str]] = {
    "career_confusion": [
        "confused about career path in data science",
        "should I learn this for job placement",
        "fresher wondering how to start career",
        "which skill is better for getting a job",
        "is this technology relevant for placements",
        "career switch to machine learning how to start",
    ],
    "course_demand": [
        "please make a full course on this topic",
        "when will you release a complete tutorial series",
        "I need a structured course to learn this",
        "course request for beginners to advanced",
        "can you create a project based learning series",
    ],
    "hardware_constraint": [
        "my laptop has low RAM how to run this",
        "no GPU available what should I use instead",
        "can I run this on Colab with free tier",
        "low end machine can I still practice",
        "cloud GPU alternative for training models",
    ],
    "purchase_signal": [
        "is this course worth buying",
        "how much does the bootcamp cost",
        "looking for discount coupon on paid course",
        "comparing paid course options",
        "will this course help me get a job",
    ],
    "content_request": [
        "please make a video on this topic next",
        "I want a tutorial on this subject",
        "cover this in your next video",
        "requesting end to end project video",
        "need a video explaining this concept",
    ],
    "frustration": [
        "I have watched many videos and still do not understand",
        "this is so confusing and poorly explained",
        "frustrated after months of learning no results",
        "tired of all theory no practical application",
        "thinking of giving up on this technology",
    ],
    "positive_feedback": [
        "this is the best explanation I have seen",
        "thank you so much finally understood this concept",
        "amazing video very helpful and clear",
        "subscribed because of this video great content",
        "you explained it better than any other resource",
    ],
    "comparison": [
        "which is better technology A or technology B",
        "should I use this framework or the other one",
        "comparing two libraries for production use",
        "difference between these two approaches",
        "pros and cons of each option",
    ],
    "roadmap_request": [
        "what is the complete roadmap to learn this",
        "step by step guide from beginner to advanced",
        "how long will it take to master this skill",
        "learning path and resources for this topic",
        "structured plan for learning from scratch",
    ],
    "general_comment": [
        "nice video keep it up",
        "good content",
        "thanks for sharing",
        "interesting topic",
    ],
}

# ── Rule patterns (high-precision, fast) ────────────────────────────────────────
_RULES: Dict[str, List[re.Pattern]] = {
    "career_confusion": [
        re.compile(r"\b(fresher|entry.?level|should i learn|career|placement|job)\b", re.I),
        re.compile(r"\b(confused|dilemma|which (to|should|first))\b", re.I),
    ],
    "course_demand": [
        re.compile(r"\b(make.*(course|series|playlist|tutorial)|course.*(when|please|kab))\b", re.I),
        re.compile(r"(course|playlist|series) (chahiye|bana do|request)", re.I),
    ],
    "hardware_constraint": [
        re.compile(r"\b(8gb|4gb|low.?end|no gpu|without gpu|ram|colab|free tier)\b", re.I),
        re.compile(r"(gpu nahi|laptop.*(run|handle)|m1 mac)", re.I),
    ],
    "purchase_signal": [
        re.compile(r"\b(buy|purchase|coupon|discount|price|cost|worth it|enroll)\b", re.I),
        re.compile(r"(course kharidna|paid course)", re.I),
    ],
    "content_request": [
        re.compile(r"\b(please (make|do|cover|create)|can you (do|make|cover)|request)\b", re.I),
        re.compile(r"(video chahiye|next video|please bhai.*video)", re.I),
    ],
    "frustration": [
        re.compile(r"\b(frustrated|stuck|quit|hopeless|6 months.*no job|no job.*months)\b", re.I),
        re.compile(r"\b(still (don't|dont) understand|watched.*still|confusing)\b", re.I),
    ],
    "positive_feedback": [
        re.compile(r"\b(best.*explanation|finally understood|gold|amazing|subscribed.*because)\b", re.I),
        re.compile(r"(bahut acha|bahut badhiya|acha samjhaya)", re.I),
    ],
    "comparison": [
        re.compile(r"\b(vs\.?|versus|or|better|difference between|compare)\b.*\b(or|vs|versus)\b", re.I),
        re.compile(r"\b\w+ (vs|or|versus) \w+.*\?", re.I),
    ],
    "roadmap_request": [
        re.compile(r"\b(roadmap|learning path|step.?by.?step|how long|order to learn)\b", re.I),
    ],
}


class IntentClassifier:
    """
    Hybrid intent classifier.
    Call predict() on a cleaned DataFrame with embeddings already computed.
    """

    def __init__(self, config: dict):
        self.cfg = config.get("intent", {})
        self.strategy = self.cfg.get("strategy", "hybrid")
        self.emb_threshold = self.cfg.get("embedding_similarity_threshold", 0.45)
        self.confidence_threshold = self.cfg.get("confidence_threshold", 0.4)
        self.zero_shot_model_name = self.cfg.get("zero_shot_model", "facebook/bart-large-mnli")
        self.categories = self.cfg.get("categories", list(INTENT_PROTOTYPES.keys()))

        self._encoder = None
        self._prototype_embeddings: Optional[Dict[str, np.ndarray]] = None
        self._zero_shot_pipeline = None

    # ── Public API ──────────────────────────────────────────────────────────────

    def fit_prototypes(self, embedding_model_name: str = None):
        """
        Embeds intent prototype phrases to create per-intent centroids.
        Must be called before predict().
        """
        from sentence_transformers import SentenceTransformer
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model_name = embedding_model_name or "paraphrase-multilingual-MiniLM-L12-v2"

        logger.info(f"Building intent prototypes with '{model_name}'...")
        model = SentenceTransformer(model_name, device=device)

        self._prototype_embeddings = {}
        for intent, phrases in INTENT_PROTOTYPES.items():
            if intent not in self.categories:
                continue
            emb = model.encode(phrases, convert_to_numpy=True, normalize_embeddings=True)
            # Centroid of all prototype phrases for this intent
            self._prototype_embeddings[intent] = emb.mean(axis=0)
            # Re-normalize centroid
            norm = np.linalg.norm(self._prototype_embeddings[intent])
            if norm > 0:
                self._prototype_embeddings[intent] /= norm

        logger.info(f"Prototypes built for {len(self._prototype_embeddings)} intents")

    def predict(
        self,
        df: pd.DataFrame,
        embeddings: np.ndarray,
        text_col: str = "cleaned_text",
    ) -> pd.DataFrame:
        """
        Classifies intent for each comment using hybrid strategy.

        Args:
            df: Cleaned DataFrame.
            embeddings: (N, D) normalized embeddings (same order as df).
            text_col: Text column for rule matching and zero-shot fallback.

        Returns:
            df with added: predicted_intent, intent_confidence, intent_source
        """
        if self._prototype_embeddings is None:
            logger.info("Prototypes not fitted. Running fit_prototypes()...")
            self.fit_prototypes()

        df = df.copy()
        texts = df[text_col].fillna("").tolist()

        predicted_intents = []
        confidences = []
        sources = []

        # Track how many went to each stage
        rule_hits, emb_hits, zs_hits = 0, 0, 0

        for i, (text, emb) in enumerate(zip(texts, embeddings)):
            intent, conf, source = self._classify_one(text, emb)
            predicted_intents.append(intent)
            confidences.append(conf)
            sources.append(source)

            if source == "rules":
                rule_hits += 1
            elif source == "embedding":
                emb_hits += 1
            else:
                zs_hits += 1

        df["predicted_intent"] = predicted_intents
        df["intent_confidence"] = confidences
        df["intent_source"] = sources

        logger.info(
            f"Intent classification complete | "
            f"rules={rule_hits} | embedding={emb_hits} | zero_shot={zs_hits}"
        )
        dist = pd.Series(predicted_intents).value_counts().to_dict()
        logger.info(f"Intent distribution: {dist}")

        return df

    def predict_batch_zero_shot(self, df: pd.DataFrame, text_col: str = "cleaned_text") -> pd.DataFrame:
        """
        Alternative: classify all using zero-shot only.
        Use this if embedding similarity is insufficient and you want max accuracy.
        Warning: ~3-5 min per 1000 comments on Colab T4.
        """
        texts = df[text_col].fillna("").tolist()
        intents, confs = self._zero_shot_batch(texts)
        df = df.copy()
        df["predicted_intent"] = intents
        df["intent_confidence"] = confs
        df["intent_source"] = "zero_shot"
        return df

    # ── Private ─────────────────────────────────────────────────────────────────

    def _classify_one(
        self, text: str, embedding: np.ndarray
    ) -> Tuple[str, float, str]:
        # Stage 1: Rules
        intent, conf = self._apply_rules(text)
        if intent is not None:
            return intent, conf, "rules"

        # Stage 2: Embedding similarity
        if self.strategy in ("hybrid", "embedding"):
            intent, conf = self._embedding_similarity(embedding)
            if conf >= self.emb_threshold:
                return intent, conf, "embedding"

        # Stage 3: Zero-shot (only for hybrid, expensive)
        if self.strategy == "hybrid":
            intent, conf = self._zero_shot_single(text)
            return intent, conf, "zero_shot"

        # Default fallback
        return "general_comment", 0.0, "fallback"

    def _apply_rules(self, text: str) -> Tuple[Optional[str], float]:
        """Returns (intent, confidence) or (None, 0) if no rule fires."""
        matches = {}
        for intent, patterns in _RULES.items():
            if intent not in self.categories:
                continue
            count = sum(1 for p in patterns if p.search(text))
            if count > 0:
                matches[intent] = count

        if not matches:
            return None, 0.0

        best = max(matches, key=matches.get)
        # Confidence: number of matching patterns normalized, capped at 0.9
        conf = min(0.9, 0.5 + 0.2 * matches[best])
        return best, conf

    def _embedding_similarity(self, embedding: np.ndarray) -> Tuple[str, float]:
        """Cosine similarity between comment embedding and intent centroids."""
        best_intent = "general_comment"
        best_score = 0.0

        for intent, proto in self._prototype_embeddings.items():
            sim = float(np.dot(embedding, proto))  # both normalized → dot = cosine
            if sim > best_score:
                best_score = sim
                best_intent = intent

        return best_intent, round(best_score, 4)

    def _zero_shot_single(self, text: str) -> Tuple[str, float]:
        """BART zero-shot for a single comment."""
        results = self._zero_shot_batch([text])
        return results[0][0], results[1][0]

    def _zero_shot_batch(self, texts: List[str]) -> Tuple[List[str], List[float]]:
        if self._zero_shot_pipeline is None:
            from transformers import pipeline
            import torch
            device = 0 if torch.cuda.is_available() else -1
            logger.info(f"Loading zero-shot model '{self.zero_shot_model_name}'...")
            self._zero_shot_pipeline = pipeline(
                "zero-shot-classification",
                model=self.zero_shot_model_name,
                device=device,
            )

        # Readable labels for BART (it uses these in its prompt internally)
        readable_labels = {
            "career_confusion": "career confusion or job advice",
            "course_demand": "course or tutorial request",
            "hardware_constraint": "hardware or GPU limitation",
            "purchase_signal": "buying or pricing inquiry",
            "content_request": "video or content request",
            "frustration": "frustration or negative experience",
            "positive_feedback": "praise or positive feedback",
            "comparison": "comparison between tools or technologies",
            "roadmap_request": "learning roadmap or study plan",
            "general_comment": "general comment",
        }
        candidate_labels = [readable_labels[c] for c in self.categories]
        label_to_intent = {v: k for k, v in readable_labels.items()}

        intents, confs = [], []
        batch_size = 16  # zero-shot is slow; keep batches small to show progress

        for i in tqdm(range(0, len(texts), batch_size), desc="Zero-shot"):
            batch = texts[i: i + batch_size]
            batch = [t if t.strip() else "general comment" for t in batch]
            try:
                results = self._zero_shot_pipeline(
                    batch,
                    candidate_labels=candidate_labels,
                    multi_label=False,
                )
                if isinstance(results, dict):
                    results = [results]
                for r in results:
                    best_label = r["labels"][0]
                    best_score = r["scores"][0]
                    intents.append(label_to_intent.get(best_label, "general_comment"))
                    confs.append(round(float(best_score), 4))
            except Exception as e:
                logger.warning(f"Zero-shot batch {i} failed: {e}")
                for _ in batch:
                    intents.append("general_comment")
                    confs.append(0.0)

        return intents, confs

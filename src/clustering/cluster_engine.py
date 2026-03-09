"""
clustering/cluster_engine.py

Dimensionality reduction + density-based clustering on comment embeddings.

Pipeline:
  embeddings (384-dim) → UMAP (5-dim) → HDBSCAN → cluster labels + metadata

Why UMAP before HDBSCAN:
- HDBSCAN's density estimation degrades in high-dim spaces (curse of dimensionality)
- UMAP preserves local and global structure better than PCA for text embeddings
- 5-dim latent space is a good trade-off: enough structure, not too dense

Why HDBSCAN over KMeans:
- Comments don't form spherical clusters
- Number of clusters is unknown upfront
- HDBSCAN naturally handles noise (cluster label -1)
- Hierarchical — can zoom in/out on cluster granularity

Failure mode to watch:
- If HDBSCAN returns 1 giant cluster or all noise, lower min_cluster_size
  or increase UMAP n_components. Usually happens with too-small datasets.
"""

import logging
from typing import Tuple, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer

from src.utils.logger import get_logger

logger = get_logger("Clustering")


class ClusterEngine:
    """
    Handles dimensionality reduction and clustering.
    Separate fit() and predict() to allow incremental clustering of new data.
    """

    def __init__(self, config: dict):
        self.cfg = config.get("clustering", {})
        self.reducer_type = self.cfg.get("reducer", "umap")
        self.algorithm = self.cfg.get("algorithm", "hdbscan")
        self.top_n = self.cfg.get("top_n_representative", 5)
        self.min_quality = self.cfg.get("min_cluster_quality_score", 0.1)

        self._reducer = None
        self._clusterer = None
        self._fitted = False

    # ── Public API ──────────────────────────────────────────────────────────────

    def fit_transform(
        self,
        embeddings: np.ndarray,
        df: pd.DataFrame,
        text_col: str = "cleaned_text",
    ) -> pd.DataFrame:
        """
        Full pipeline: reduce → cluster → label → return annotated DataFrame.

        Args:
            embeddings: (N, D) normalized embeddings from CommentEncoder.
            df: Cleaned comments DataFrame (same row order as embeddings).
            text_col: Column used for representative comment extraction and TF-IDF.

        Returns:
            df with added columns: cluster_id, cluster_label, is_noise, cluster_size,
            cluster_quality, is_representative.
        """
        assert len(embeddings) == len(df), "Embedding count must match DataFrame rows"

        logger.info(f"Input: {len(embeddings)} embeddings, dim={embeddings.shape[1]}")

        # Step 1: Dimensionality reduction
        reduced = self._reduce(embeddings)
        logger.info(f"Reduced to shape: {reduced.shape}")

        # Step 2: Clustering
        labels = self._cluster(reduced)
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        noise_pct = 100 * (labels == -1).mean()
        logger.info(f"Found {n_clusters} clusters | Noise: {noise_pct:.1f}%")

        # Step 3: Annotate DataFrame
        df = df.copy()
        df["cluster_id"] = labels

        # Step 4: Cluster metadata
        df = self._add_cluster_metadata(df, reduced, text_col)

        return df

    def get_cluster_summary(
        self,
        df: pd.DataFrame,
        text_col: str = "cleaned_text",
        top_n: int = None,
    ) -> pd.DataFrame:
        """
        Returns a cluster-level summary DataFrame.
        One row per cluster with: size, top keywords, representative comments, quality score.
        """
        top_n = top_n or self.top_n
        valid = df[df["cluster_id"] != -1].copy()

        summaries = []
        for cluster_id, group in valid.groupby("cluster_id"):
            texts = group[text_col].tolist()
            keywords = self._extract_tfidf_keywords(texts, n=10)
            rep_comments = self._get_representative_comments(group, top_n)

            summaries.append({
                "cluster_id": cluster_id,
                "size": len(group),
                "keywords": ", ".join(keywords),
                "top_comments": rep_comments,
                "quality_score": group["cluster_quality"].iloc[0],
                "avg_engagement": group["engagement_score"].mean() if "engagement_score" in group else None,
                "avg_sentiment": group["sentiment_score"].mean() if "sentiment_score" in group else None,
                "dominant_intent": group["predicted_intent"].mode()[0] if "predicted_intent" in group else None,
            })

        summary_df = pd.DataFrame(summaries).sort_values("size", ascending=False)
        return summary_df

    # ── Reduction ───────────────────────────────────────────────────────────────

    def _reduce(self, embeddings: np.ndarray) -> np.ndarray:
        if self.reducer_type == "umap":
            return self._umap_reduce(embeddings)
        elif self.reducer_type == "pca":
            return self._pca_reduce(embeddings)
        else:
            raise ValueError(f"Unknown reducer: {self.reducer_type}")

    def _umap_reduce(self, embeddings: np.ndarray) -> np.ndarray:
        import umap
        n_components = self.cfg.get("umap_n_components", 5)
        n_neighbors = self.cfg.get("umap_n_neighbors", 15)
        min_dist = self.cfg.get("umap_min_dist", 0.0)
        metric = self.cfg.get("umap_metric", "cosine")

        # For very small datasets, cap n_components and n_neighbors
        n = len(embeddings)
        n_components = min(n_components, n - 2)
        n_neighbors = min(n_neighbors, n - 1)

        logger.info(f"UMAP: n_components={n_components}, n_neighbors={n_neighbors}")
        self._reducer = umap.UMAP(
            n_components=n_components,
            n_neighbors=n_neighbors,
            min_dist=min_dist,
            metric=metric,
            random_state=42,
            verbose=False,
        )
        return self._reducer.fit_transform(embeddings)

    def _pca_reduce(self, embeddings: np.ndarray) -> np.ndarray:
        n_components = min(self.cfg.get("umap_n_components", 50), embeddings.shape[1])
        self._reducer = PCA(n_components=n_components, random_state=42)
        logger.info(f"PCA: n_components={n_components}")
        return self._reducer.fit_transform(embeddings)

    # ── Clustering ──────────────────────────────────────────────────────────────

    def _cluster(self, reduced: np.ndarray) -> np.ndarray:
        if self.algorithm == "hdbscan":
            return self._hdbscan_cluster(reduced)
        elif self.algorithm == "kmeans":
            return self._kmeans_cluster(reduced)
        else:
            raise ValueError(f"Unknown algorithm: {self.algorithm}")

    def _hdbscan_cluster(self, reduced: np.ndarray) -> np.ndarray:
        import hdbscan
        min_cluster_size = self.cfg.get("hdbscan_min_cluster_size", 10)
        min_samples = self.cfg.get("hdbscan_min_samples", 5)
        metric = self.cfg.get("hdbscan_metric", "euclidean")

        # Scale min_cluster_size to dataset size
        n = len(reduced)
        min_cluster_size = min(min_cluster_size, max(5, n // 20))

        logger.info(f"HDBSCAN: min_cluster_size={min_cluster_size}, min_samples={min_samples}")
        self._clusterer = hdbscan.HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            metric=metric,
            cluster_selection_method="eom",
            prediction_data=True,
        )
        return self._clusterer.fit_predict(reduced)

    def _kmeans_cluster(self, reduced: np.ndarray) -> np.ndarray:
        from sklearn.cluster import KMeans
        k = self.cfg.get("kmeans_n_clusters", 15)
        k = min(k, len(reduced) - 1)
        logger.info(f"KMeans: k={k}")
        self._clusterer = KMeans(n_clusters=k, random_state=42, n_init=10)
        return self._clusterer.fit_predict(reduced)

    # ── Metadata ─────────────────────────────────────────────────────────────────

    def _add_cluster_metadata(
        self,
        df: pd.DataFrame,
        reduced: np.ndarray,
        text_col: str,
    ) -> pd.DataFrame:
        df["is_noise"] = df["cluster_id"] == -1

        # Cluster sizes
        cluster_sizes = df.groupby("cluster_id")["cluster_id"].transform("count")
        df["cluster_size"] = cluster_sizes

        # Per-cluster quality score using silhouette (approximated per cluster)
        df["cluster_quality"] = 0.0
        valid_mask = ~df["is_noise"]
        if valid_mask.sum() > 2 and len(df[valid_mask]["cluster_id"].unique()) > 1:
            try:
                sil_scores = silhouette_score(
                    reduced[valid_mask.values],
                    df.loc[valid_mask, "cluster_id"].values,
                    sample_size=min(5000, valid_mask.sum()),
                    random_state=42,
                )
                # Assign same global silhouette to all — per-sample would be expensive
                df.loc[valid_mask, "cluster_quality"] = float(sil_scores)
                logger.info(f"Global silhouette score: {sil_scores:.4f}")
            except Exception as e:
                logger.warning(f"Silhouette computation failed: {e}")

        # Representative comments per cluster (highest quality_score)
        df["is_representative"] = False
        for cid, group in df[valid_mask].groupby("cluster_id"):
            if "quality_score" in group.columns:
                top_idx = group.nlargest(self.top_n, "quality_score").index
            else:
                top_idx = group.head(self.top_n).index
            df.loc[top_idx, "is_representative"] = True

        return df

    # ── TF-IDF keywords ──────────────────────────────────────────────────────────

    def _extract_tfidf_keywords(self, texts: list, n: int = 10) -> list:
        """
        TF-IDF keywords for a cluster.
        Better than simple frequency for distinguishing cluster-specific vocab.
        """
        if len(texts) < 2:
            return texts[0].split()[:n] if texts else []

        try:
            vec = TfidfVectorizer(
                max_features=500,
                stop_words="english",
                ngram_range=(1, 2),
                min_df=1,
            )
            tfidf_matrix = vec.fit_transform(texts)
            scores = np.asarray(tfidf_matrix.mean(axis=0)).flatten()
            top_indices = scores.argsort()[::-1][:n]
            vocab = vec.get_feature_names_out()
            return [vocab[i] for i in top_indices]
        except Exception:
            return []

    def _get_representative_comments(
        self,
        group: pd.DataFrame,
        top_n: int,
    ) -> list:
        if "quality_score" in group.columns:
            top = group.nlargest(top_n, "quality_score")["cleaned_text"].tolist()
        else:
            top = group.head(top_n)["cleaned_text"].tolist()
        return top

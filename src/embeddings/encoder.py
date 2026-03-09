"""
embeddings/encoder.py

Multilingual sentence embeddings using sentence-transformers.

Model choice: paraphrase-multilingual-MiniLM-L12-v2
- 50+ languages including Hindi/Hinglish
- 384-dim embeddings
- ~120ms/batch on CPU, ~15ms on GPU
- 117M params — fits in Colab T4 (15GB VRAM) easily

Alternatives and when to switch:
- paraphrase-multilingual-mpnet-base-v2: higher quality, 2x slower
- LaBSE: best multilingual alignment, heavier (471M params)
- text-embedding-3-small (OpenAI): best quality, costs money, needs API

Caching strategy:
  numpy .npy cache keyed by comment_id hash.
  On Colab, cache in /content/drive/MyDrive/CreatorLens/data/processed/
  so it survives runtime restarts.
"""

import hashlib
import logging
import os
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.utils.logger import get_logger

logger = get_logger("Embeddings")


class CommentEncoder:
    """
    Encodes cleaned comment text into dense embeddings.
    Handles batching, GPU offload, and disk caching.
    """

    def __init__(self, config: dict):
        self.cfg = config.get("embeddings", {})
        self.model_name = self.cfg.get("model_name", "paraphrase-multilingual-MiniLM-L12-v2")
        self.batch_size = self.cfg.get("batch_size", 64)
        self.normalize = self.cfg.get("normalize", True)
        self.cache_embeddings = self.cfg.get("cache_embeddings", True)
        self.cache_path = config.get("paths", {}).get(
            "embeddings_cache", "data/processed/embeddings_cache.npy"
        )

        self._model = None  # lazy load

    @property
    def model(self):
        """Lazy model loading — don't load until first encode() call."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
            logger.info(f"Loading '{self.model_name}' on {device}...")
            self._model = SentenceTransformer(self.model_name, device=device)
            logger.info(f"Model loaded. Embedding dim: {self._model.get_sentence_embedding_dimension()}")
        return self._model

    def encode(self, df: pd.DataFrame, text_col: str = "cleaned_text") -> np.ndarray:
        """
        Main entry point. Returns (N, D) embedding matrix.

        Args:
            df: Cleaned comments DataFrame. Must have text_col.
            text_col: Column to encode. Use 'cleaned_text' from preprocessor.

        Returns:
            np.ndarray of shape (N, embedding_dim), float32, L2-normalized if normalize=True.
        """
        if text_col not in df.columns:
            raise ValueError(f"Column '{text_col}' not found. Run cleaner first.")

        texts = df[text_col].fillna("").tolist()

        # Cache key: hash of all texts + model name
        cache_key = self._compute_cache_key(texts)
        cached = self._load_cache(cache_key)
        if cached is not None:
            logger.info(f"Cache hit — loaded {cached.shape} embeddings")
            return cached

        logger.info(f"Encoding {len(texts)} comments in batches of {self.batch_size}...")
        embeddings = self._batch_encode(texts)

        if self.normalize:
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1, norms)  # avoid div-by-zero
            embeddings = embeddings / norms

        if self.cache_embeddings:
            self._save_cache(cache_key, embeddings)

        logger.info(f"Encoding complete. Shape: {embeddings.shape}")
        return embeddings

    # ── Private ─────────────────────────────────────────────────────────────────

    def _batch_encode(self, texts: list) -> np.ndarray:
        all_embeddings = []
        for i in tqdm(range(0, len(texts), self.batch_size), desc="Encoding"):
            batch = texts[i: i + self.batch_size]
            # sentence_transformers handles device placement internally
            batch_emb = self.model.encode(
                batch,
                convert_to_numpy=True,
                show_progress_bar=False,
                normalize_embeddings=False,  # we normalize ourselves after cache
            )
            all_embeddings.append(batch_emb)
        return np.vstack(all_embeddings).astype(np.float32)

    def _compute_cache_key(self, texts: list) -> str:
        content = self.model_name + "".join(texts)
        return hashlib.md5(content.encode()).hexdigest()[:16]

    def _load_cache(self, key: str) -> Optional[np.ndarray]:
        if not self.cache_embeddings:
            return None
        path = Path(self.cache_path).parent / f"emb_{key}.npy"
        if path.exists():
            return np.load(str(path))
        return None

    def _save_cache(self, key: str, embeddings: np.ndarray):
        path = Path(self.cache_path).parent / f"emb_{key}.npy"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(path), embeddings)
        logger.info(f"Embeddings cached at {path}")

    def embedding_dim(self) -> int:
        return self.model.get_sentence_embedding_dimension()

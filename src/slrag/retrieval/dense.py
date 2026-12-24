from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Callable, Protocol

import numpy as np

from slrag.schemas import Hit, Passage


class Encoder(Protocol):
    def encode(self, texts: list[str], *, is_query: bool) -> np.ndarray:
        """Return a float32 array of shape (len(texts), dim), each row normalised."""
        ...


class SentenceTransformerEncoder:
    """A local embedding model run through the sentence-transformers library.

    Model-specific details (like the query instruction below) live here, so
    swapping models never touches the retriever.
    """

    # BGE v1.5 models were trained to see this instruction in front of short
    # search queries (passages get no prefix). It is optional but helps a little.
    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        batch_size: int = 32,
        max_seq_length: int = 512,
    ) -> None:
        # Imported here so everything else works without the heavy library installed.
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.slug = model_name.split("/")[-1]  # used to name the cache folder
        self._batch_size = batch_size
        self._model = SentenceTransformer(model_name)
        self._model.max_seq_length = max_seq_length

    def encode(self, texts: list[str], *, is_query: bool) -> np.ndarray:
        if is_query:
            texts = [self.QUERY_PREFIX + t for t in texts]
        vectors = self._model.encode(
            texts,
            batch_size=self._batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return vectors.astype(np.float32)


def _fingerprint(ids: list[str]) -> str:
    """A short signature of the corpus, to notice when cached vectors are stale."""
    return hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()


def build_embeddings(
    passages: list[Passage],
    encoder: Encoder,
    cache_dir: Path | None = None,
    shard_size: int = 2048,
    progress: Callable[[str], None] = print,
) -> np.ndarray:
    """Embed every passage, saving progress to disk in blocks ("shards").

    Embedding 61k passages on a laptop CPU is a long job. If it is interrupted
    (lid closed, Ctrl+C), the finished shards are kept and the next run only
    does the remainder. If the corpus itself changed, old shards are discarded.
    """
    ids = [p.id for p in passages]
    texts = [f"{p.title} {p.text}".strip() for p in passages]

    if cache_dir is None:
        return encoder.encode(texts, is_query=False)

    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / "meta.json"
    fingerprint = _fingerprint(ids)
    if meta_path.exists() and json.loads(meta_path.read_text())["fingerprint"] != fingerprint:
        for old in cache_dir.glob("shard_*.npy"):
            old.unlink()
    meta_path.write_text(json.dumps({"fingerprint": fingerprint, "n": len(ids)}))

    started = time.perf_counter()
    parts = []
    for start in range(0, len(texts), shard_size):
        shard_path = cache_dir / f"shard_{start:07d}.npy"
        expected_rows = min(shard_size, len(texts) - start)

        if shard_path.exists():
            try:
                cached = np.load(shard_path)
                if len(cached) == expected_rows:
                    parts.append(cached)
                    continue
            except (OSError, ValueError):
                pass  # unreadable or half-written: just recompute it

        vectors = encoder.encode(texts[start : start + shard_size], is_query=False)
        # Write to a temp name, then rename: a crash mid-write can't leave a
        # corrupt file under the real shard name.
        tmp_path = shard_path.with_suffix(".tmp.npy")
        np.save(tmp_path, vectors)
        tmp_path.replace(shard_path)
        parts.append(vectors)
        done = min(start + shard_size, len(texts))
        progress(f"embedded {done}/{len(texts)} passages ({time.perf_counter() - started:.0f}s)")

    return np.vstack(parts)


class DenseRetriever:
    def __init__(self, ids: list[str], embeddings: np.ndarray, encoder: Encoder) -> None:
        if len(ids) != len(embeddings):
            raise ValueError("need exactly one embedding per passage id")
        self._ids = ids
        self._embeddings = embeddings
        self._encoder = encoder

    @classmethod
    def build(
        cls,
        passages: list[Passage],
        encoder: Encoder,
        cache_dir: Path | None = None,
        shard_size: int = 2048,
    ) -> "DenseRetriever":
        embeddings = build_embeddings(passages, encoder, cache_dir, shard_size)
        return cls([p.id for p in passages], embeddings, encoder)

    def search(self, query: str, k: int) -> list[Hit]:
        if not query.strip():
            return []
        query_vector = self._encoder.encode([query], is_query=True)[0]
        scores = self._embeddings @ query_vector  # cosine similarity with every passage
        k = min(k, len(scores))
        # argpartition finds the k best without fully sorting 61k scores; then we
        # sort just those k, best first, breaking ties by corpus order.
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.lexsort((top, -scores[top]))]
        return [Hit(self._ids[i], float(scores[i])) for i in top]
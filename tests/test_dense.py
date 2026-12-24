import re
import zlib

import numpy as np
import pytest

from slrag.retrieval.dense import DenseRetriever
from slrag.schemas import Passage

DIM = 64


class FakeEncoder:
    """Hashes words into a fixed-size vector, so texts sharing words get similar vectors."""

    def __init__(self, fail_after_calls=None):
        self.doc_calls = 0
        self.fail_after_calls = fail_after_calls

    def encode(self, texts, *, is_query):
        if not is_query:
            if self.fail_after_calls is not None and self.doc_calls >= self.fail_after_calls:
                raise RuntimeError("simulated crash")
            self.doc_calls += 1
        out = np.zeros((len(texts), DIM), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                out[row, zlib.crc32(word.encode()) % DIM] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


PASSAGES = [
    Passage("a", "stock market capitalization explained"),
    Passage("b", "net asset value of a mutual fund"),
    Passage("c", "how to bake sourdough bread"),
    Passage("d", "interest rates and bond prices"),
    Passage("e", "retirement savings accounts"),
]


def test_relevant_passage_ranks_first():
    r = DenseRetriever.build(PASSAGES, FakeEncoder())
    assert r.search("mutual fund net asset value", 3)[0].passage_id == "b"


def test_scores_descend_and_k_is_capped_at_corpus_size():
    hits = DenseRetriever.build(PASSAGES, FakeEncoder()).search("bond prices", 50)
    assert len(hits) == len(PASSAGES)
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_blank_query_returns_nothing():
    assert DenseRetriever.build(PASSAGES, FakeEncoder()).search("   ", 3) == []


def test_ties_break_by_corpus_order():
    twins = [Passage("first", "same words"), Passage("second", "same words")]
    hits = DenseRetriever.build(twins, FakeEncoder()).search("same words", 2)
    assert [h.passage_id for h in hits] == ["first", "second"]


def test_mismatched_ids_and_vectors_rejected():
    with pytest.raises(ValueError):
        DenseRetriever(["a", "b"], np.zeros((3, DIM), dtype=np.float32), FakeEncoder())


def test_cache_is_reused_on_second_build(tmp_path):
    DenseRetriever.build(PASSAGES, FakeEncoder(), tmp_path, shard_size=2, )
    second = FakeEncoder()
    DenseRetriever.build(PASSAGES, second, tmp_path, shard_size=2)
    assert second.doc_calls == 0  # everything came from disk


def test_cache_is_discarded_when_corpus_changes(tmp_path):
    DenseRetriever.build(PASSAGES, FakeEncoder(), tmp_path, shard_size=2)
    other = [Passage("x", "completely different corpus"), Passage("y", "another passage")]
    encoder = FakeEncoder()
    r = DenseRetriever.build(other, encoder, tmp_path, shard_size=2)
    assert encoder.doc_calls == 1
    assert r.search("different corpus", 1)[0].passage_id == "x"


def test_interrupted_build_resumes_from_finished_shards(tmp_path):
    crashing = FakeEncoder(fail_after_calls=1)  # finishes shard 0, dies on shard 1
    with pytest.raises(RuntimeError):
        DenseRetriever.build(PASSAGES, crashing, tmp_path, shard_size=2)
    assert (tmp_path / "shard_0000000.npy").exists()

    resumed = FakeEncoder()
    r = DenseRetriever.build(PASSAGES, resumed, tmp_path, shard_size=2)
    assert resumed.doc_calls == 2  # shards 1 and 2 only (5 passages = 3 shards of 2,2,1)
    assert r.search("sourdough bread", 1)[0].passage_id == "c"
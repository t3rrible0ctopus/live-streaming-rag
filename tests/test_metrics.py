from slrag.eval.metrics import mean_ignore_none, recall_at_k


def test_recall_partial():
    assert recall_at_k(["a", "x", "b"], ["a", "b", "c"], k=3) == 2 / 3


def test_recall_respects_k():
    assert recall_at_k(["x", "a"], ["a"], k=1) == 0.0


def test_recall_no_gold_is_none():
    assert recall_at_k(["a"], [], k=5) is None


def test_mean_ignore_none():
    assert mean_ignore_none([1.0, None, 0.0]) == 0.5
    assert mean_ignore_none([None]) is None

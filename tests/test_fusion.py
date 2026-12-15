from slrag.retrieval.fusion import reciprocal_rank_fusion


def test_item_in_both_lists_ranks_first():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "d"]])
    assert fused[0][0] == "b"


def test_scores_descend_and_cover_all_ids():
    fused = reciprocal_rank_fusion([["a", "b"], ["c", "a"]])
    scores = [s for _, s in fused]
    assert scores == sorted(scores, reverse=True)
    assert {p for p, _ in fused} == {"a", "b", "c"}


def test_empty_input():
    assert reciprocal_rank_fusion([]) == []

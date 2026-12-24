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


def test_heavier_weight_lets_one_list_win():
    lists = [["bm25_pick", "x"], ["dense_pick", "y"]]
    assert reciprocal_rank_fusion(lists)[0][0] == "bm25_pick"  # equal weights: tie, broken by id
    assert reciprocal_rank_fusion(lists, weights=[1, 3])[0][0] == "dense_pick"


def test_zero_weight_ignores_a_list_for_ordering():
    fused = reciprocal_rank_fusion([["a", "b"], ["c", "d"]], weights=[0, 1])
    assert [p for p, _ in fused][:2] == ["c", "d"]


def test_weight_count_must_match_list_count():
    import pytest

    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a"], ["b"]], weights=[1.0])
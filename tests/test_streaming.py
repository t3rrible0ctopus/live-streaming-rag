from slrag.pipeline.streaming import simulate_stream


def test_partials_grow_word_by_word():
    assert list(simulate_stream("how do bonds work")) == [
        "how",
        "how do",
        "how do bonds",
        "how do bonds work",
    ]

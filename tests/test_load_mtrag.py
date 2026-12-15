import json

from slrag.ingest.load_mtrag import (
    load_conversations,
    load_passages,
    load_qrels,
    split_query_id,
)

CONV = "e9dd465e8dd63a80dda8f3ce9cba6848"


def _write_task_files(tmp_path):
    (tmp_path / "qrels").mkdir()
    (tmp_path / "qrels" / "dev.tsv").write_text(
        "query-id\tcorpus-id\tscore\n"
        f"{CONV}<::>1\t471123-0-798\t1\n"
        f"{CONV}<::>1\t414940-0-474\t1\n"
        f"{CONV}<::>2\t416727-0-1356\t1\n",
        encoding="utf-8",
    )
    last = [
        {"_id": f"{CONV}<::>2", "text": "|user|: Which is more important?"},  # out of order on purpose
        {"_id": f"{CONV}<::>1", "text": "|user|:  What's the difference between Market Cap and NAV?"},
    ]
    rewrite = [
        {"_id": f"{CONV}<::>1", "text": "|user|:  What's the difference between Market Cap and NAV?"},
        {"_id": f"{CONV}<::>2", "text": "|user|: Which one is more important, Market Cap or NAV?"},
    ]
    for name, rows in (("fiqa_lastturn.jsonl", last), ("fiqa_rewrite.jsonl", rewrite)):
        (tmp_path / name).write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")


def test_split_query_id():
    assert split_query_id(f"{CONV}<::>12") == (CONV, 12)


def test_qrels_group_gold_by_query(tmp_path):
    _write_task_files(tmp_path)
    gold = load_qrels(tmp_path / "qrels" / "dev.tsv")
    assert gold[f"{CONV}<::>1"] == ["471123-0-798", "414940-0-474"]
    assert gold[f"{CONV}<::>2"] == ["416727-0-1356"]


def test_conversation_is_rebuilt_in_turn_order(tmp_path):
    _write_task_files(tmp_path)
    (conv,) = load_conversations(tmp_path)
    assert [t.index for t in conv.turns] == [1, 2]
    assert conv.turns[0].question == "What's the difference between Market Cap and NAV?"
    assert conv.turns[1].question == "Which is more important?"
    assert conv.turns[1].rewrite == "Which one is more important, Market Cap or NAV?"
    assert conv.turns[1].gold_passage_ids == ["416727-0-1356"]
    assert conv.turns[1].query_id == f"{CONV}<::>2"


def test_passage_loading(tmp_path):
    p = tmp_path / "fiqa.jsonl"
    p.write_text(
        json.dumps({"_id": "10171-0-2129", "id": "10171-0-2129", "url": "", "text": "hello", "title": ""}),
        encoding="utf-8",
    )
    (passage,) = load_passages(p)
    assert passage.id == "10171-0-2129" and passage.text == "hello"
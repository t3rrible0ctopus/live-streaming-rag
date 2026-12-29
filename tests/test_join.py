from slrag.ingest.join_conversations import join_conversations, load_raw_fiqa_conversations
from slrag.schemas import Conversation, Turn

import json


def raw_conv(domain, texts_and_tags):
    messages = []
    for text, answerability in texts_and_tags:
        messages.append({"speaker": "user", "text": text,
                         "enrichments": {"Question Type": ["Factoid"], "Multi-Turn": ["N/A"],
                                         "Answerability": [answerability]}})
        messages.append({"speaker": "agent", "text": "reply"})
    return {"domain": domain, "retriever": {"collection": {"name": domain}}, "messages": messages}


FIQA = "mt-rag-fiqa-beir-elser"
RAW = [
    raw_conv("mt-rag-clapnq-elser", [("cardinals game?", "UNANSWERABLE")]),
    raw_conv(FIQA, [("What is NAV?", "ANSWERABLE"), ("thanks!", "CONVERSATIONAL"), ("  Which is better? ", "PARTIAL")]),
]


def task_conv():
    return Conversation("hash1", [
        Turn("hash1", 1, "What is NAV?", gold_passage_ids=["p1"]),
        Turn("hash1", 3, "Which is better?", rewrite="Which is better, NAV or market cap?", gold_passage_ids=["p2"]),
    ])


def test_skipped_turns_are_recovered_with_labels(tmp_path):
    path = tmp_path / "conversations.json"
    path.write_text(json.dumps(RAW), encoding="utf-8")
    fiqa_only = load_raw_fiqa_conversations(path)
    assert len(fiqa_only) == 1

    (joined,), report = join_conversations([task_conv()], fiqa_only)
    assert report.matched == 1 and report.unmatched_ids == [] and report.index_mismatches == 0
    assert [t.index for t in joined.turns] == [1, 2, 3]
    skipped = joined.turns[1]
    assert (skipped.question, skipped.answerability, skipped.in_retrieval_task) == ("thanks!", "CONVERSATIONAL", False)
    assert skipped.gold_passage_ids == []


def test_task_turns_keep_their_gold_and_rewrite_and_gain_labels():
    (joined,), _ = join_conversations([task_conv()], [RAW[1]])
    third = joined.turns[2]
    assert third.index == 3 and third.gold_passage_ids == ["p2"]
    assert third.rewrite == "Which is better, NAV or market cap?"
    assert third.answerability == "PARTIAL" and third.in_retrieval_task


def test_unmatched_conversation_is_kept_and_reported():
    odd = Conversation("hashX", [Turn("hashX", 1, "a question nobody recorded")])
    (kept,), report = join_conversations([odd], [RAW[1]])
    assert report.unmatched_ids == ["hashX"] and kept is odd


def test_turn_number_mismatch_is_counted():
    shifted = Conversation("h", [Turn("h", 7, "What is NAV?")])  # real position is 1
    _, report = join_conversations([shifted], [RAW[1]])
    assert report.matched == 1 and report.index_mismatches == 1

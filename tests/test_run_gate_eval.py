from slrag.eval.run_gate_eval import evaluate_gate, labelled_turns_with_history, needs_search_truth, score_gate
from slrag.schemas import Conversation, Turn


def turn(i, text, label):
    return Turn("c", i, text, answerability=label)


def test_truth_comes_from_the_conversational_label():
    assert needs_search_truth(turn(1, "q", "ANSWERABLE")) is True
    assert needs_search_truth(turn(1, "q", "UNANSWERABLE")) is True
    assert needs_search_truth(turn(1, "thanks", "CONVERSATIONAL")) is False
    assert needs_search_truth(turn(1, "q", None)) is None


def test_score_counts_the_four_outcomes():
    counts = score_gate([(False, False), (False, True), (True, False), (True, True), (True, True)])
    assert counts == {"turns": 5, "correct_skips": 1, "false_skips": 1, "missed_skips": 1, "correct_searches": 2}


def test_history_contains_every_earlier_turn_but_unlabelled_turns_are_dropped():
    conv = Conversation("c", [turn(1, "a", "ANSWERABLE"), turn(2, "thanks", "CONVERSATIONAL"),
                              turn(3, "b", None), turn(4, "c", "PARTIAL")])
    items = labelled_turns_with_history([conv])
    assert [t.question for t, _ in items] == ["a", "thanks", "c"]
    assert items[2][1] == ["a", "thanks", "b"]


def test_evaluate_gate_runs_a_gate_over_the_items():
    conv = Conversation("c", [turn(1, "what is nav", "ANSWERABLE"), turn(2, "thanks", "CONVERSATIONAL")])
    counts = evaluate_gate(labelled_turns_with_history([conv]), lambda history, utterance: "thanks" not in utterance)
    assert counts["correct_skips"] == 1 and counts["correct_searches"] == 1


def test_list_errors_separates_the_two_mistakes():
    from slrag.eval.run_gate_eval import list_errors

    items = [(turn(1, "real q", "ANSWERABLE"), []), (turn(2, "omg.", "CONVERSATIONAL"), []),
             (turn(3, "thanks", "CONVERSATIONAL"), []), (turn(4, "keyword", "ANSWERABLE"), [])]
    decisions = [False, True, False, True]   # skipped a real question; searched on chit-chat
    false_skips, missed_skips = list_errors(items, decisions)
    assert [t.question for t in false_skips] == ["real q"]
    assert [t.question for t in missed_skips] == ["omg."]


def test_stratified_sample_keeps_every_skippable_turn_and_the_fragments_first():
    from slrag.eval.run_gate_eval import stratified_sample

    items = []
    for i in range(1, 101):
        label = "CONVERSATIONAL" if i in (10, 50) else "ANSWERABLE"
        t = turn(i, f"turn {i}", label)
        if i in (20, 60, 90):
            t.question_type = "Keyword"
        items.append((t, []))
    sample = stratified_sample(items, 12)
    questions = [t.question for t, _ in sample]
    assert len(sample) == 12 and len(set(questions)) == 12
    for must in ("turn 10", "turn 50", "turn 20", "turn 60", "turn 90"):
        assert must in questions
    order = [int(q.split()[1]) for q in questions]
    assert order == sorted(order)  # original order preserved


def test_stratified_sample_respects_a_tiny_limit_without_crashing():
    from slrag.eval.run_gate_eval import stratified_sample

    items = [(turn(i, f"t{i}", "CONVERSATIONAL" if i < 5 else "ANSWERABLE"), []) for i in range(20)]
    assert len(stratified_sample(items, 3)) >= 3
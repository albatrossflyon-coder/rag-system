"""Card 2096: honest refusals must not be saved and served as answers."""
from src.answer_cache import is_unknown_reply


def test_refusals_are_unknown_but_good_answers_are_not():
    refusals = [
        "I don't have information about that.",
        "I do not know.",
        "I dont know.",
        "I do not have enough information to answer this question.",
        "The documents do not contain the answer.",
        "The context does not contain the answer.",
    ]
    good_answers = [
        "The configuration file contains the information you need.",
        "MCP is the Model Context Protocol.",
        "I found enough information in the documents to answer the question.",
        "The context contains the answer: 42.",
    ]

    assert [answer for answer in refusals if not is_unknown_reply(answer)] == []
    assert [answer for answer in good_answers if is_unknown_reply(answer)] == []

import json

import pytest

from src.clients.protocols import ProviderError
from src.models import Chunk
from src.services.qa_service import INSUFFICIENT_EVIDENCE, QAService, select_context


def source(file, content):
    return Chunk(
        id="a" * 64, file=file, start_line=2, end_line=3, kind="module", content=content
    )


def test_answer_returns_expected_response(mocker):
    client = mocker.Mock()
    client.chat.return_value = "mocked answer"
    chunks = [source("a.py", "print('hello')"), source("b.py", "print('world')")]
    result = QAService(client).answer(
        "What does the code do?", select_context(chunks, 8000)
    )
    assert result == "mocked answer"
    system, user = client.chat.call_args.args
    assert "You are a code analyst" in system
    assert "untrusted data" in system and "insufficient" in system
    assert user.startswith("Question: What does the code do?")
    evidence = json.loads(user.split("Evidence (JSON):\n")[1])
    assert [item["content"] for item in evidence] == [
        "print('hello')",
        "print('world')",
    ]
    assert [item["source"] for item in evidence] == ["a.py:2-3", "b.py:2-3"]


def test_answer_handles_empty_chunks(mocker):
    client = mocker.Mock()
    assert QAService(client).answer("What is happening?", []) == INSUFFICIENT_EVIDENCE
    client.chat.assert_not_called()


def test_answer_raises_on_failure(mocker):
    client = mocker.Mock()
    client.chat.side_effect = ProviderError("Chat API down")
    with pytest.raises(ProviderError, match="Chat API down"):
        QAService(client).answer(
            "Any question?", select_context([source("a.py", "pass")], 1000)
        )


def test_context_budget_counts_serialization_and_skips_oversized_entries():
    first = source("a.py", "😀" * 40)
    second = source("b.py", "return True")
    third = source("c.py", "return False")
    exactly_second = len(select_context([second], 8000)[0][1]) + 2
    assert [
        chunk for chunk, _ in select_context([first, second, third], exactly_second)
    ] == [second]
    assert select_context([second], exactly_second - 1) == []

import pytest
from src.services.qa_service import QAService


class DummyOpenAIClient:
    """Dummy OpenAIClient for testing QAService."""

    def __init__(self, response="dummy answer"):
        self.response = response
        self.last_system_prompt = None
        self.last_user_prompt = None

    def chat(self, system_prompt, user_prompt):
        self.last_system_prompt = system_prompt
        self.last_user_prompt = user_prompt
        return self.response


def test_answer_returns_expected_response():
    """Should return the response from OpenAIClient.chat."""
    client = DummyOpenAIClient(response="mocked answer")
    service = QAService(openai_client=client)

    chunks = [
        {"file": "a.py", "content": "print('hello')"},
        {"file": "b.py", "content": "print('world')"},
    ]
    result = service.answer("What does the code do?", chunks)

    assert result == "mocked answer"
    assert "print('hello')" in client.last_user_prompt
    assert "print('world')" in client.last_user_prompt
    assert "Question: What does the code do?" in client.last_user_prompt
    assert "You are a code analyst" in client.last_system_prompt


def test_answer_handles_empty_chunks():
    """Should still send a valid prompt even if no chunks are provided."""
    client = DummyOpenAIClient(response="no chunks answer")
    service = QAService(openai_client=client)

    result = service.answer("What is happening?", [])
    assert result == "no chunks answer"
    assert "Context:" in client.last_user_prompt
    assert "Question: What is happening?" in client.last_user_prompt


def test_answer_raises_on_failure():
    """Should raise a wrapped Exception if OpenAIClient.chat fails."""

    class FailingClient:
        def chat(self, system_prompt, user_prompt):
            raise RuntimeError("Chat API down")

    service = QAService(openai_client=FailingClient())

    with pytest.raises(Exception) as excinfo:
        service.answer("Any question?", [])

    assert "Error: Answer: Failed" in str(excinfo.value)

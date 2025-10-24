import pytest


@pytest.fixture(autouse=True)
def mock_settings(monkeypatch):
    """Automatically patch settings for all tests to avoid real env/config dependencies."""

    class DummySettings:
        index_file = "test_index.json"
        max_chunk_size = 50

    import src.config

    monkeypatch.setattr(src.config.settings, "settings", DummySettings)
    yield


@pytest.fixture
def mock_openai_client(mocker):
    """Provide a fake OpenAIClient with a mockable embed method."""
    mock_client = mocker.Mock()
    mock_client.embed = mocker.Mock(return_value=[0.1, 0.2, 0.3])
    return mock_client

import os
import socket

import pytest

from src.config.settings import Settings


@pytest.fixture(autouse=True)
def isolate_settings_and_network(monkeypatch, tmp_path):
    """Use a clean working directory and reject any real socket connection."""
    monkeypatch.chdir(tmp_path)
    for field in Settings.model_fields:
        for key in os.environ:
            if key.lower() == field.lower():
                monkeypatch.delenv(key)

    def deny_network(*args, **kwargs):
        pytest.fail("Tests must use mocked provider responses.")

    monkeypatch.setattr(socket.socket, "connect", deny_network)
    monkeypatch.setattr(socket.socket, "connect_ex", deny_network)
    monkeypatch.setattr(socket, "getaddrinfo", deny_network)


@pytest.fixture
def mock_openai_client(mocker):
    return mocker.Mock(embed=mocker.Mock(return_value=[0.1, 0.2, 0.3]))

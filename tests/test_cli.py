import importlib
import json
import pkgutil
from pathlib import Path

import httpx
import pytest
from click.testing import CliRunner

import main as cli
import src

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "order_desk"


def test_application_imports_and_help_need_no_key():
    for module in pkgutil.walk_packages(src.__path__, prefix="src."):
        importlib.import_module(module.name)
    result = CliRunner().invoke(cli.main, ["--help"])
    assert result.exit_code == 0
    assert all(
        argument in result.output
        for argument in ("DIRECTORY QUESTION", "--top-k", "--resume", "--offline")
    )


def test_openai_missing_credentials_are_actionable():
    result = CliRunner().invoke(cli.main, [str(EXAMPLE), "Where are routes?"])
    assert result.exit_code == 1
    assert "Set OPENAI_API_KEY" in result.output
    assert not Path(".code_index.json").exists()


def test_remote_disclosure_precedes_scanning_and_requires_opt_in(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-key-value")
    result = CliRunner().invoke(cli.main, [str(EXAMPLE), "Where are routes?"])
    assert result.exit_code == 1
    assert "Embedding sends source chunk text and your question" in result.output
    assert (
        "Generation sends your question, retrieved source, paths, line numbers and symbols"
        in result.output
    )
    assert "Pass --allow-remote" in result.output
    assert "synthetic-key-value" not in result.output
    assert not Path(".code_index.json").exists()


def test_self_hosted_remote_is_disclosed_without_openai_key(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_BASE_URL", "https://fixture.invalid/ollama")
    result = CliRunner().invoke(cli.main, [str(EXAMPLE), "Where are routes?"])
    assert result.exit_code == 1
    assert "https://fixture.invalid/ollama" in result.output
    assert "Pass --allow-remote" in result.output


def test_offline_demo_exercises_discovery_indexing_retrieval_and_resume(monkeypatch):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "invalid-ambient-provider")
    Path(".env").write_text("LLM_PROVIDER=invalid-provider\n")
    runner = CliRunner()
    args = ["--offline", "--top-k", "1", str(EXAMPLE)]
    result = runner.invoke(cli.main, [*args, "Where are API routes defined?"])
    assert result.exit_code == 0, result.output
    assert "Offline retrieval (deterministic, no model inference)" in result.output
    assert "app.py:" in result.output and "GET /" in result.output
    index = Path(".code_index.offline.json")
    original = index.read_bytes()
    saved = json.loads(original)
    assert saved["schema_version"] == 1
    assert saved["embedding"]["provider"] == "offline"
    assert saved["dimensions"] == 512
    assert any(
        chunk["symbol"] == "OrderService.process_order" for chunk in saved["index"]
    )

    result = runner.invoke(
        cli.main, ["--resume", *args, "Which service handles process_order?"]
    )
    assert result.exit_code == 0, result.output
    assert "OrderService.process_order" in result.output
    assert index.read_bytes() == original

    result = runner.invoke(cli.main, ["--resume", *args, "zzzz_unmatched"])
    assert result.exit_code == 0
    assert "Insufficient evidence" in result.output


def test_mixed_provider_end_to_end_with_hosted_generation(monkeypatch, mocker):
    Path("app.py").write_text("def retrieve_user():\n    return {'id': 1}\n")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "ollama")
    monkeypatch.setenv("OPENAI_API_KEY", "offline-placeholder")
    requests = []

    def respond(request):
        requests.append(request)
        if request.url.path == "/api/embed":
            assert request.url.host == "localhost"
            assert "authorization" not in request.headers
            return httpx.Response(200, json={"embeddings": [[1, 0]]})
        assert request.url.path == "/v1/chat/completions"
        assert request.url.host == "api.openai.com"
        evidence = json.loads(request.content)["messages"][1]["content"]
        assert "app.py:1-2" in evidence and "retrieve_user" in evidence
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "Fixture answer."}}]}
        )

    init = httpx.Client.__init__
    transport = httpx.MockTransport(respond)

    def mocked_init(self, **kwargs):
        init(self, transport=transport, **kwargs)

    constructor = mocker.patch.object(
        httpx.Client, "__init__", autospec=True, side_effect=mocked_init
    )
    result = CliRunner().invoke(
        cli.main, ["--allow-remote", ".", "How does retrieve_user work?"]
    )
    assert result.exit_code == 0, result.output
    assert [request.url.path for request in requests] == [
        "/api/embed",
        "/api/embed",
        "/v1/chat/completions",
    ]
    assert constructor.call_args.kwargs == {
        "trust_env": False,
        "follow_redirects": False,
    }
    assert "Generation sends" in result.output
    assert "Fixture answer." in result.stdout
    assert "Sources supplied to the model\napp.py:1-2" in result.stdout


def test_retrieval_only_does_not_require_generation_credentials(monkeypatch, mocker):
    monkeypatch.setenv("EMBEDDING_PROVIDER", "ollama")
    local = mocker.Mock(embed=mocker.Mock(return_value=[1.0, 0.0]))
    constructor = mocker.patch.object(cli, "_client", return_value=local)
    result = CliRunner().invoke(
        cli.main, ["--retrieve-only", "--top-k", "1", str(EXAMPLE), "Where are routes?"]
    )
    assert result.exit_code == 0, result.output
    assert "Retrieved source" in result.output
    constructor.assert_called_once()
    local.chat.assert_not_called()


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--top-k", "0", ".", "question"], "Invalid value for '--top-k'"),
        (["--resume", "--rebuild", ".", "question"], "either --resume or --rebuild"),
        ([".", " "], "Question cannot be blank"),
    ],
)
def test_cli_rejects_invalid_arguments(args, message):
    result = CliRunner().invoke(cli.main, args)
    assert result.exit_code == 2
    assert message in result.output


def test_settings_errors_do_not_display_environment_values(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "synthetic-sensitive-value")
    result = CliRunner().invoke(cli.main, [".", "question"])
    assert result.exit_code == 1
    assert "Invalid settings: llm_provider" in result.output
    assert "synthetic-sensitive-value" not in result.output

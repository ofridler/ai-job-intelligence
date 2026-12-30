import json
import os
import subprocess
import sys
from pathlib import Path

import anyio
import psycopg
import pytest
from mcp import Client, StdioServerParameters

from app import mcp_server
from app.config import Settings
from app.embeddings import EmbeddingsNotConfiguredError
from app.logging_config import setup_logging
from app.models import JobPostingIn, JobRequirements
from tests.conftest import FakeEmbeddingsClient, unit_vector

ROOT = Path(__file__).resolve().parent.parent
SECRET = "FAKE-SECRET-123"
BAD_URL = f"postgres//app:{SECRET}@db/jobs"  # malformed, so psycopg quotes it in its error


@pytest.fixture(autouse=True)
def _fakes(monkeypatch, fake_embeddings, memory_repo):
    fake_embeddings.query_vector = unit_vector(1.0)
    monkeypatch.setattr(mcp_server, "_embeddings", lambda: fake_embeddings)
    monkeypatch.setattr(mcp_server, "_repository", lambda: memory_repo)


@pytest.fixture
def add(memory_repo):
    def _add(title, similarity, skills=("Python",), policy="remote"):
        return memory_repo.save_posting(
            JobPostingIn(title=title, company="Acme", location="Haifa", description="x" * 60),
            JobRequirements(
                required_skills=list(skills),
                nice_to_have=["Docker"],
                years_experience=3,
                seniority="mid",
                remote_policy=policy,
            ),
            [f"{title} chunk"],
            [unit_vector(similarity)],
        )

    return _add


def call(name, **arguments):
    async def _call():
        async with Client(mcp_server.server) as client:
            return await client.call_tool(name, arguments)

    return anyio.run(_call)


def titles(**arguments):
    result = call("search_jobs", query="python backend", **arguments)
    assert not result.is_error, result.content
    return [r["title"] for r in result.structured_content["results"]]


def error_text(result):
    assert result.is_error
    return result.content[0].text


def test_exposes_exactly_two_read_only_tools():
    async def _list():
        async with Client(mcp_server.server) as client:
            return (await client.list_tools()).tools

    tools = {t.name: t for t in anyio.run(_list)}
    assert set(tools) == {"search_jobs", "get_posting"}
    assert all(t.annotations.read_only_hint for t in tools.values())
    # Each description points at the other tool, so a model can choose between them.
    assert "get_posting" in tools["search_jobs"].description
    assert "search_jobs" in tools["get_posting"].description
    schema = tools["search_jobs"].input_schema
    assert schema["required"] == ["query"]
    assert set(schema["properties"]) == {"query", "top_k", "remote_policy", "skill"}
    assert schema["properties"]["top_k"]["default"] == 5


def test_search_jobs_shape_and_order(add, fake_embeddings):
    add("Low", 0.2)
    high_id = add("High", 0.9)

    result = call("search_jobs", query="python backend")

    results = result.structured_content["results"]
    assert [r["title"] for r in results] == ["High", "Low"]
    assert results[0].pop("similarity") == pytest.approx(0.9)
    assert results[0] == {
        "posting_id": high_id,
        "title": "High",
        "company": "Acme",
        "location": "Haifa",
        "seniority": "mid",
        "remote_policy": "remote",
        "required_skills": ["Python"],
        "content": "High chunk",
    }
    assert fake_embeddings.calls == [("query", ["python backend"])]
    # Clients without structured output read the same data as JSON text.
    assert len(json.loads(result.content[0].text)["results"]) == 2


def test_search_jobs_filters_and_top_k(add):
    add("Remote k8s", 0.9, skills=["Kubernetes"])
    add("Hybrid k8s", 0.8, skills=["Kubernetes"], policy="hybrid")
    for i in range(5):
        add(f"Python {i}", 0.5 - i / 10)

    assert len(titles()) == 5  # the default
    assert titles(top_k=1) == ["Remote k8s"]
    assert titles(remote_policy="hybrid") == ["Hybrid k8s"]
    assert titles(skill="k8s") == ["Remote k8s", "Hybrid k8s"]  # same aliases as the API
    assert titles(skill="k8s", remote_policy="hybrid") == ["Hybrid k8s"]
    assert titles(skill="Rust") == []


@pytest.mark.parametrize(
    "arguments",
    [{}, {"query": " "}, {"query": "x", "top_k": 0}, {"query": "x", "top_k": 11}],
)
def test_search_jobs_rejects_invalid_arguments(arguments, fake_embeddings):
    assert call("search_jobs", **arguments).is_error
    assert fake_embeddings.calls == []


def test_get_posting_shape(add):
    posting_id = add("Backend Engineer", 0.5)

    assert call("get_posting", posting_id=posting_id).structured_content == {
        "posting_id": posting_id,
        "title": "Backend Engineer",
        "company": "Acme",
        "location": "Haifa",
        "description": "x" * 60,
        "requirements": {
            "required_skills": ["Python"],
            "nice_to_have": ["Docker"],
            "years_experience": 3,
            "seniority": "mid",
            "remote_policy": "remote",
        },
    }


def test_get_posting_unknown_id():
    assert "No posting has ID 99" in error_text(call("get_posting", posting_id=99))


def test_search_failures_have_fixed_messages(monkeypatch):
    monkeypatch.setattr(mcp_server, "_embeddings", lambda: FakeEmbeddingsClient(fail=True))
    assert "embeddings service failed" in error_text(call("search_jobs", query="x"))

    def not_configured():
        raise EmbeddingsNotConfiguredError

    monkeypatch.setattr(mcp_server, "_embeddings", not_configured)
    assert "no EMBEDDING_API_KEY" in error_text(call("search_jobs", query="x"))


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (psycopg.OperationalError(f"cannot connect to {BAD_URL}"), "database is unavailable"),
        (RuntimeError(f"key {SECRET}"), "Internal error"),
    ],
)
@pytest.mark.parametrize(
    ("tool", "arguments"), [("search_jobs", {"query": "x"}), ("get_posting", {"posting_id": 1})]
)
def test_exception_text_never_reaches_client_or_logs(
    monkeypatch, capfd, error, message, tool, arguments
):
    def broken():
        raise error

    monkeypatch.setattr(mcp_server, "_repository", broken)
    setup_logging("INFO", stream=sys.stderr)
    try:
        result = call(tool, **arguments)
    finally:
        setup_logging("INFO")

    assert message in error_text(result)
    assert SECRET not in result.model_dump_json()
    out, err = capfd.readouterr()
    assert out == ""
    assert type(error).__name__ in err  # logged, by type only
    assert SECRET not in err


def test_server_uses_a_read_only_repository(monkeypatch):
    monkeypatch.undo()  # drop the fakes, to look at the real wiring
    monkeypatch.setattr(mcp_server, "get_settings", lambda: Settings(_env_file=None))
    assert mcp_server._repository()._read_only is True


def test_module_imports_cleanly():
    code = "import sys, app.mcp_server; sys.exit('app.main' in sys.modules)"
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=60
    )
    assert (result.returncode, result.stdout, result.stderr) == (0, "", "")


def test_stdio_server_hides_a_malformed_database_url():
    """The real command, end to end. The bad URL fails before any connection is made."""
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "app.mcp_server"],
        cwd=ROOT,
        env={**os.environ, "DATABASE_URL": BAD_URL, "EMBEDDING_API_KEY": ""},
    )

    async def _run():
        async with Client(params) as client:
            tools = (await client.list_tools()).tools
            return tools, await client.call_tool("get_posting", {"posting_id": 1})

    tools, result = anyio.run(_run)
    assert {t.name for t in tools} == {"search_jobs", "get_posting"}
    assert "database is unavailable" in error_text(result)
    assert SECRET not in result.model_dump_json()

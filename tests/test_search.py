import pytest
from fastapi.testclient import TestClient

from app.main import app, get_embeddings_client
from app.models import JobPostingIn, JobRequirements
from tests.conftest import FakeEmbeddingsClient, unit_vector

client = TestClient(app)


@pytest.fixture
def add(fake_embeddings, memory_repo):
    """Store a posting with one chunk per given similarity to the query."""
    fake_embeddings.query_vector = unit_vector(1.0)

    def _add(title, *similarities, years=3, skills=("Python",), policy="remote"):
        return memory_repo.save_posting(
            JobPostingIn(title=title, company="Acme", location="Haifa", description="x" * 60),
            JobRequirements(
                required_skills=list(skills),
                nice_to_have=["Docker"],
                years_experience=years,
                seniority="mid",
                remote_policy=policy,
            ),
            [f"{title} {s}" for s in similarities],
            [unit_vector(s) for s in similarities],
        )

    return _add


def search(**body):
    response = client.post("/jobs/search", json={"query": "python backend", **body})
    assert response.status_code == 200, response.text
    return response.json()["results"]


def titles(**body):
    return [r["title"] for r in search(**body)]


def test_results_are_ranked_best_first_with_all_fields(add, fake_embeddings):
    add("Low", 0.2)
    high_id = add("High", 0.9)
    add("Middle", 0.5)

    results = search()
    assert [r["title"] for r in results] == ["High", "Middle", "Low"]
    assert [r["similarity"] for r in results] == pytest.approx([0.9, 0.5, 0.2])
    assert results[0] == {
        "posting_id": high_id,
        "title": "High",
        "company": "Acme",
        "location": "Haifa",
        "seniority": "mid",
        "remote_policy": "remote",
        "required_skills": ["Python"],
        "content": "High 0.9",
        "similarity": pytest.approx(0.9),
    }
    # Embedded as a query, not as a document.
    assert fake_embeddings.calls == [("query", ["python backend"])]


def test_posting_appears_once_with_its_best_chunk(add):
    add("Multi", 0.1, 0.8, 0.7)
    add("Single", 0.75)
    assert [r["content"] for r in search()] == ["Multi 0.8", "Single 0.75"]


def test_top_k_is_respected_and_defaults_to_five(add):
    for i in range(7):
        add(f"Job {i}", 0.9 - i / 10)
    assert titles(top_k=2) == ["Job 0", "Job 1"]
    assert len(titles()) == 5
    assert len(titles(top_k=50)) == 7


def test_remote_policy_filter(add):
    add("Remote", 0.5, policy="remote")
    add("Onsite", 0.9, policy="onsite")
    add("Unknown", 0.8, policy=None)
    assert titles(remote_policy="remote") == ["Remote"]


def test_max_years_filter_is_inclusive_and_drops_unknown(add):
    add("Two", 0.5, years=2)
    add("Three", 0.4, years=3)
    add("Eight", 0.9, years=8)
    add("Unknown", 0.8, years=None)
    assert titles(max_years_experience=3) == ["Two", "Three"]


def test_skill_filter_ignores_case_and_matches_whole_names(add):
    add("Java", 0.5, skills=["Java"])
    add("JavaScript", 0.9, skills=["JavaScript"])
    assert titles(skill=" jAVA ") == ["Java"]


def test_skill_filter_applies_aliases(add):
    add("Platform", 0.5, skills=["Kubernetes"])
    add("Backend", 0.9)
    assert titles(skill="k8s") == ["Platform"]


def test_filters_combine_and_apply_before_top_k(add):
    add("Match", 0.1)
    add("Too senior", 0.9, years=9)
    add("Onsite", 0.8, policy="onsite")
    add("Wrong skill", 0.7, skills=["Go"])
    filters = {"remote_policy": "remote", "max_years_experience": 5, "skill": "python"}
    assert titles(top_k=1, **filters) == ["Match"]


def test_no_match_returns_empty_list(add):
    add("Backend", 0.9)
    assert search(skill="COBOL") == []


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"query": "   "},
        {"query": "python", "top_k": 0},
        {"query": "python", "top_k": 51},
        {"query": "python", "max_years_experience": -1},
        {"query": "python", "skill": " "},
    ],
)
def test_invalid_body_returns_422_without_embedding(body, fake_embeddings):
    assert client.post("/jobs/search", json=body).status_code == 422
    assert fake_embeddings.calls == []


def test_embedding_failure_returns_502():
    app.dependency_overrides[get_embeddings_client] = lambda: FakeEmbeddingsClient(fail=True)
    response = client.post("/jobs/search", json={"query": "python"})
    assert response.status_code == 502
    assert response.json()["error"] == "embeddings_upstream_error"


def test_missing_embedding_key_returns_503():
    del app.dependency_overrides[get_embeddings_client]
    response = client.post("/jobs/search", json={"query": "python"})
    assert response.status_code == 503
    assert response.json()["error"] == "embeddings_not_configured"

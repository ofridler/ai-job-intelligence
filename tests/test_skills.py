import pytest

from app.models import JobRequirements
from app.skills import ALIASES, normalize_requirements, normalize_skills


def test_strips_whitespace_and_drops_empties():
    assert normalize_skills(["  Python ", "", "   ", "\tGo\n"]) == ["Python", "Go"]


def test_dedupes_case_insensitively_keeping_first_occurrence():
    assert normalize_skills(["Python", "python", "Docker", "PYTHON", "docker"]) == [
        "Python",
        "Docker",
    ]


@pytest.mark.parametrize(
    ("alias", "canonical"),
    [
        ("postgres", "PostgreSQL"),
        ("Postgres", "PostgreSQL"),
        ("postgresql", "PostgreSQL"),
        ("k8s", "Kubernetes"),
        ("K8S", "Kubernetes"),
        ("kubernetes", "Kubernetes"),
        ("js", "JavaScript"),
        ("javascript", "JavaScript"),
        ("ts", "TypeScript"),
        ("typescript", "TypeScript"),
    ],
)
def test_aliases_map_to_canonical(alias, canonical):
    assert normalize_skills([alias]) == [canonical]


def test_alias_and_canonical_collapse_to_one():
    assert normalize_skills([" postgres", "PostgreSQL", "k8s", "Kubernetes"]) == [
        "PostgreSQL",
        "Kubernetes",
    ]


def test_aliases_match_whole_items_only():
    # No substring rewriting: "TSLint" and "Node.js" are not "ts" / "js".
    assert normalize_skills(["TSLint", "Node.js"]) == ["TSLint", "Node.js"]


def test_unknown_skills_pass_through_unchanged():
    assert normalize_skills(["CI/CD", "gRPC", "English"]) == ["CI/CD", "gRPC", "English"]


def test_alias_map_stays_small_and_lowercase_keyed():
    assert all(key == key.lower() for key in ALIASES)
    assert len(ALIASES) <= 12


def test_requirements_skill_in_both_lists_stays_required():
    req = JobRequirements(
        required_skills=["postgres", "Python"],
        nice_to_have=["PostgreSQL", "k8s", "python", " "],
        years_experience=3,
        seniority="mid",
        remote_policy="hybrid",
    )
    result = normalize_requirements(req)
    assert result.required_skills == ["PostgreSQL", "Python"]
    assert result.nice_to_have == ["Kubernetes"]
    assert (result.years_experience, result.seniority, result.remote_policy) == (3, "mid", "hybrid")
    assert req.required_skills == ["postgres", "Python"]  # input left untouched

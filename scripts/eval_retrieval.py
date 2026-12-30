"""Score job search against labelled queries. Manual only: makes a real Voyage call.

Usage (from the repo root, with EMBEDDING_API_KEY in .env and the database running):
    uv run python -m scripts.eval_retrieval

Not part of CI. Each case goes through search_jobs, the function behind
POST /jobs/search. The queries are embedded up front in one request, with the same
model and input type, because one request per case runs into Voyage's rate limits.
"""

import argparse
import logging
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from pydantic import Field, TypeAdapter

from app.config import get_settings
from app.embeddings import EmbeddingsError, VoyageEmbeddingsClient
from app.main import get_embeddings_client, search_jobs
from app.models import JobSearchIn, SearchFilters
from app.repository import PostgresPostingRepository

CASES_PATH = Path(__file__).resolve().parent.parent / "evals" / "retrieval_cases.json"
TOP_K = 3


class RetrievalCase(SearchFilters, extra="forbid"):
    query: str
    expected: list[str] = Field(min_length=1)  # every relevant company, best first
    reason: str

    @property
    def filters(self) -> dict[str, str | int]:
        return self.model_dump(include=set(SearchFilters.model_fields), exclude_none=True)


@dataclass(frozen=True)
class CaseResult:
    case: RetrievalCase
    got: list[str]
    similarities: list[float]


class PrecomputedQueries:
    """An EmbeddingsClient that serves query vectors embedded earlier in one batch."""

    def __init__(self, client: VoyageEmbeddingsClient, queries: list[str]) -> None:
        self._vectors = dict(zip(queries, client.embed_queries(queries), strict=True))

    def embed_query(self, text: str) -> list[float]:
        return self._vectors[text]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError("the eval only searches")


def load_cases(path: Path = CASES_PATH) -> list[RetrievalCase]:
    return TypeAdapter(list[RetrievalCase]).validate_json(path.read_bytes())


def recall_at_k(expected: Sequence[str], got: Sequence[str], k: int) -> float:
    """Share of the expected items found in the top k."""
    return len(set(expected) & set(got[:k])) / len(set(expected))


def precision_at_k(expected: Sequence[str], got: Sequence[str], k: int) -> float:
    """Expected items in the top k, divided by k even when fewer were returned."""
    return len(set(expected) & set(got[:k])) / k


def first_hit_rank(expected: Sequence[str], got: Sequence[str]) -> int | None:
    """1-based rank of the first expected item, or None if there is none."""
    return next((rank for rank, item in enumerate(got, start=1) if item in expected), None)


def reciprocal_rank(expected: Sequence[str], got: Sequence[str]) -> float:
    rank = first_hit_rank(expected, got)
    return 1 / rank if rank else 0.0


def in_expected_order(expected: Sequence[str], got: Sequence[str]) -> bool:
    """All expected items were returned, in the expected relative order."""
    return [item for item in got if item in expected] == list(expected)


def mean_metrics(pairs: Sequence[tuple[Sequence[str], Sequence[str]]]) -> dict[str, float]:
    """Average each metric over (expected, got) pairs."""
    if not pairs:
        raise ValueError("need at least one case")
    n = len(pairs)
    return {
        "recall@1": sum(recall_at_k(e, g, 1) for e, g in pairs) / n,
        "recall@3": sum(recall_at_k(e, g, 3) for e, g in pairs) / n,
        "precision@3": sum(precision_at_k(e, g, 3) for e, g in pairs) / n,
        "MRR": sum(reciprocal_rank(e, g) for e, g in pairs) / n,
    }


def check_corpus(repository: PostgresPostingRepository, cases: list[RetrievalCase]) -> None:
    """The labels only hold for exactly the postings they were written against."""
    with repository.connect() as conn:
        rows = conn.execute("SELECT company FROM job_postings ORDER BY company").fetchall()
    stored = [str(row[0]) for row in rows]
    labelled = sorted({company for case in cases for company in case.expected})
    if sorted(stored) != labelled:
        sys.exit(f"Labels do not match the database. Labelled: {labelled}. Stored: {stored}.")


def run() -> list[CaseResult]:
    settings = get_settings()
    cases = load_cases()
    repository = PostgresPostingRepository(settings.database_url.get_secret_value())
    check_corpus(repository, cases)

    try:
        client = get_embeddings_client(settings)
        if not isinstance(client, VoyageEmbeddingsClient):
            raise TypeError("expected the real Voyage client")
        embeddings = PrecomputedQueries(client, [case.query for case in cases])
    except EmbeddingsError as exc:
        sys.exit(f"No results: {exc}. If this is a rate limit, wait a minute and retry.")

    results: list[CaseResult] = []
    for case in cases:
        search = JobSearchIn.model_validate({"query": case.query, "top_k": TOP_K, **case.filters})
        hits = search_jobs(search, embeddings, repository).results
        results.append(CaseResult(case, [h.company for h in hits], [h.similarity for h in hits]))
    return results


def print_table(results: list[CaseResult]) -> None:
    headers = ["#", "query", "filters", "expected", "got (similarity)", "rank", "order OK"]
    rows = [
        [
            str(i),
            r.case.query,
            ", ".join(f"{k}={v}" for k, v in r.case.filters.items()) or "-",
            ", ".join(r.case.expected),
            ", ".join(f"{c} {s:.3f}" for c, s in zip(r.got, r.similarities, strict=True)) or "-",
            str(first_hit_rank(r.case.expected, r.got) or "miss"),
            "yes" if in_expected_order(r.case.expected, r.got) else "NO",
        ]
        for i, r in enumerate(results, start=1)
    ]
    widths = [max(len(row[i]) for row in [headers, *rows]) for i in range(len(headers))]
    print(" | ".join(h.ljust(w) for h, w in zip(headers, widths, strict=True)))
    print("-+-".join("-" * w for w in widths))
    for row in rows:
        print(" | ".join(c.ljust(w) for c, w in zip(row, widths, strict=True)))


def print_summary(results: list[CaseResult]) -> None:
    groups = {
        "all": results,
        "unfiltered": [r for r in results if not r.case.filters],
        "filtered": [r for r in results if r.case.filters],
    }
    for name, group in groups.items():
        if not group:
            continue
        scores = mean_metrics([(r.case.expected, r.got) for r in group])
        # A perfect ranking scores this: got == expected.
        best = mean_metrics([(r.case.expected, r.case.expected) for r in group])
        cells = ", ".join(f"{m} {scores[m]:.3f} (best {best[m]:.3f})" for m in scores)
        print(f"{name} ({len(group)} cases): {cells}")


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    logging.getLogger("app").setLevel(logging.WARNING)

    results = run()
    print_table(results)
    print()
    print_summary(results)


if __name__ == "__main__":
    main()

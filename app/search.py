"""Job search, shared by POST /jobs/search and the job-fit agent."""

from app.embeddings import EmbeddingsClient
from app.models import JobSearchIn, JobSearchResult, SearchFilters
from app.repository import PostingRepository
from app.skills import normalize_skills


def search_postings(
    search: JobSearchIn, embeddings: EmbeddingsClient, repository: PostingRepository
) -> list[JobSearchResult]:
    # Stored skills went through the same aliases, so "k8s" must become "Kubernetes" here too.
    skill = normalize_skills([search.skill])[0] if search.skill else None
    filters = SearchFilters(
        remote_policy=search.remote_policy,
        max_years_experience=search.max_years_experience,
        skill=skill,
    )
    vector = embeddings.embed_query(search.query)
    return repository.search(vector, search.top_k, filters)

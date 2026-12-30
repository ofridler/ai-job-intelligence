import logging
from types import SimpleNamespace

import pytest
import voyageai.error

from app.embeddings import (
    BATCH_SIZE,
    EMBEDDING_DIM,
    EmbeddingsRequestError,
    VoyageEmbeddingsClient,
)

API_KEY = "pa-SECRET-TEST-KEY"


class StubVoyage:
    """Stands in for voyageai.Client: records calls, returns fixed-size vectors."""

    def __init__(self, error: Exception | None = None, dim: int = EMBEDDING_DIM) -> None:
        self.error = error
        self.dim = dim
        self.calls: list[dict] = []

    def embed(self, texts, model=None, input_type=None, output_dimension=None):
        self.calls.append(
            {
                "texts": list(texts),
                "model": model,
                "input_type": input_type,
                "output_dimension": output_dimension,
            }
        )
        if self.error is not None:
            raise self.error
        return SimpleNamespace(
            embeddings=[[0.5] * self.dim for _ in texts], total_tokens=7 * len(texts)
        )


def make(stub: StubVoyage) -> VoyageEmbeddingsClient:
    return VoyageEmbeddingsClient(api_key=API_KEY, model="voyage-4-lite", client=stub)


@pytest.fixture
def app_logs(caplog):
    logger = logging.getLogger("app")
    logger.addHandler(caplog.handler)
    caplog.set_level(logging.INFO, logger="app")
    yield caplog
    logger.removeHandler(caplog.handler)


def test_documents_use_document_input_type():
    stub = StubVoyage()
    vectors = make(stub).embed_documents(["chunk one", "chunk two"])
    assert len(vectors) == 2 and all(len(v) == EMBEDDING_DIM for v in vectors)
    assert stub.calls == [
        {
            "texts": ["chunk one", "chunk two"],
            "model": "voyage-4-lite",
            "input_type": "document",
            "output_dimension": EMBEDDING_DIM,
        }
    ]


def test_query_uses_query_input_type():
    stub = StubVoyage()
    vector = make(stub).embed_query("python jobs in tel aviv")
    assert len(vector) == EMBEDDING_DIM
    assert [c["input_type"] for c in stub.calls] == ["query"]
    assert stub.calls[0]["texts"] == ["python jobs in tel aviv"]


def test_queries_share_one_request():
    stub = StubVoyage()
    vectors = make(stub).embed_queries(["one", "two"])
    assert len(vectors) == 2
    assert [(c["input_type"], c["texts"]) for c in stub.calls] == [("query", ["one", "two"])]


def test_documents_are_batched_in_order():
    stub = StubVoyage()
    texts = [f"t{i}" for i in range(BATCH_SIZE * 2 + 5)]
    vectors = make(stub).embed_documents(texts)
    assert len(vectors) == len(texts)
    assert [len(c["texts"]) for c in stub.calls] == [BATCH_SIZE, BATCH_SIZE, 5]
    assert [t for c in stub.calls for t in c["texts"]] == texts


def test_no_documents_makes_no_call():
    stub = StubVoyage()
    assert make(stub).embed_documents([]) == []
    assert stub.calls == []


@pytest.mark.parametrize(
    "error",
    [
        voyageai.error.RateLimitError("SDK-INTERNAL-DETAIL"),
        voyageai.error.ServiceUnavailableError("SDK-INTERNAL-DETAIL"),
        voyageai.error.AuthenticationError("SDK-INTERNAL-DETAIL"),
        voyageai.error.APIConnectionError("SDK-INTERNAL-DETAIL"),
    ],
)
def test_sdk_errors_are_wrapped_without_leaks(error, app_logs):
    with pytest.raises(EmbeddingsRequestError) as excinfo:
        make(StubVoyage(error=error)).embed_documents(["secret posting text"])
    assert excinfo.value.__cause__ is None
    assert "SDK-INTERNAL-DETAIL" not in str(excinfo.value)
    [record] = [r for r in app_logs.records if r.getMessage() == "embeddings_call_failed"]
    assert record.error_type == type(error).__name__
    assert API_KEY not in app_logs.text and "secret posting text" not in app_logs.text


def test_wrong_dimension_is_an_error():
    with pytest.raises(EmbeddingsRequestError):
        make(StubVoyage(dim=512)).embed_documents(["chunk"])


def test_success_log_has_counts_not_text(app_logs):
    make(StubVoyage()).embed_documents(["secret posting text"])
    [record] = [r for r in app_logs.records if r.getMessage() == "embeddings_call"]
    assert (record.model, record.input_type, record.count, record.total_tokens) == (
        "voyage-4-lite",
        "document",
        1,
        7,
    )
    assert API_KEY not in app_logs.text and "secret posting text" not in app_logs.text

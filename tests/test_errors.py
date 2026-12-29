import logging

from fastapi.testclient import TestClient

from app.main import app


@app.get("/_test/boom", include_in_schema=False)
def _boom():
    raise RuntimeError("secret internal detail")


client = TestClient(app, raise_server_exceptions=False)


def test_unhandled_exception_returns_safe_500():
    response = client.get("/_test/boom")
    assert response.status_code == 500
    body = response.json()
    assert set(body) == {"error", "request_id"}
    assert body["error"] == "internal_error"
    assert body["request_id"] == response.headers["X-Request-ID"]
    assert "Traceback" not in response.text
    assert "secret internal detail" not in response.text


def test_request_log_line_has_fields_and_no_body(caplog):
    logger = logging.getLogger("app")
    logger.addHandler(caplog.handler)
    try:
        response = client.post(
            "/jobs/analyze",
            json={
                "title": "Engineer",
                "company": "Acme",
                "description": "UNIQUE_BODY_MARKER " * 5,
            },
        )
    finally:
        logger.removeHandler(caplog.handler)

    records = [r for r in caplog.records if r.name == "app.request"]
    assert len(records) == 1
    record = records[0]
    assert record.method == "POST"
    assert record.path == "/jobs/analyze"
    assert record.status == response.status_code
    assert isinstance(record.duration_ms, float)
    assert record.request_id == response.headers["X-Request-ID"]
    assert "UNIQUE_BODY_MARKER" not in caplog.text

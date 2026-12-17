"""FastAPI endpoints (main.py) with storage, retrieval and the LLM stubbed out."""

import os

import pytest
from fastapi.testclient import TestClient

import main
from tests.conftest import make_pdf


@pytest.fixture
def client():
    return TestClient(main.app)


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_ingest_rejects_non_pdf(client):
    response = client.post("/ingest", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert response.status_code == 400


def test_ingest_rejects_pdf_without_text_and_cleans_up(client):
    before = set(os.listdir(main.DATA_DIR))
    response = client.post("/ingest", files={"file": ("scan.pdf", make_pdf([""]), "application/pdf")})
    assert response.status_code == 422
    assert set(os.listdir(main.DATA_DIR)) == before      # uploaded file was removed


def test_ingest_rejects_corrupted_pdf(client):
    response = client.post("/ingest", files={"file": ("bad.pdf", b"not really a pdf", "application/pdf")})
    assert response.status_code == 422


def test_ingest_stores_page_aware_chunks(client, monkeypatch):
    stored = {}

    def fake_store(chunks, document_id, document_name):
        stored.update(chunks=chunks, name=document_name)

    monkeypatch.setattr(main, "build_vector_store", fake_store)
    pdf = make_pdf(["Total energy consumed 48,16,41,954", "Scope 1 emissions 3,64,59,294"])
    response = client.post("/ingest", files={"file": ("brsr.pdf", pdf, "application/pdf")})
    body = response.json()
    assert response.status_code == 200
    assert body["pages_extracted"] == 2 and body["chunks_stored"] == 2
    assert [c["page_start"] for c in stored["chunks"]] == [1, 2]
    assert stored["name"] == "brsr.pdf"


def test_ingest_reports_storage_outage_as_503(client, monkeypatch):
    def broken(*args, **kwargs):
        raise ConnectionError("qdrant down")
    monkeypatch.setattr(main, "build_vector_store", broken)
    response = client.post("/ingest", files={"file": ("brsr.pdf", make_pdf(["text"]), "application/pdf")})
    assert response.status_code == 503


def _source(chunk_id, score, page=35):
    return {"chunk_id": chunk_id, "document_id": "d", "document_name": "brsr.pdf",
            "page_start": page, "page_end": page, "chunk_index": 0, "text": "t", "score": score}


def test_query_returns_answer_with_page_sources_and_applies_threshold(client, monkeypatch):
    monkeypatch.setattr(main, "hybrid_search",
                        lambda q, n_results, alpha, document_id: [_source("a", 0.02), _source("b", 0.001, 36)])
    monkeypatch.setattr(main, "generate_answer", lambda q, retrieved: f"{len(retrieved)} sources")
    response = client.post("/query", json={"question": "Total energy?", "hybrid_threshold": 0.01})
    body = response.json()
    assert response.status_code == 200
    assert body["answer"] == "1 sources"
    assert [s["page_start"] for s in body["sources"]] == [35]


def test_query_rejects_blank_question(client):
    assert client.post("/query", json={"question": "   "}).status_code == 400


def test_query_reports_retrieval_outage_as_503(client, monkeypatch):
    def broken(*args, **kwargs):
        raise ConnectionError("qdrant down")
    monkeypatch.setattr(main, "hybrid_search", broken)
    assert client.post("/query", json={"question": "Total energy?"}).status_code == 503

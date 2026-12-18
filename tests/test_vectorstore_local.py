"""Local (on-disk) Qdrant mode: store, filter, search and delete without a server."""

import importlib


def test_local_mode_round_trip(tmp_path, monkeypatch):
    monkeypatch.delenv("QDRANT_URL", raising=False)
    monkeypatch.setenv("QDRANT_PATH", str(tmp_path / "qdrant"))
    import vectorstore
    vs = importlib.reload(vectorstore)
    try:
        chunks = [
            {"page_start": 1, "page_end": 1, "chunk_index": 0, "text": "Total energy consumed"},
            {"page_start": 2, "page_end": 2, "chunk_index": 0, "text": "Scope 1 emissions"},
        ]
        vectors = [[1.0] + [0.0] * 383, [0.0, 1.0] + [0.0] * 382]
        vs.store_chunks(chunks, vectors, "doc-a", "a.pdf")
        vs.store_chunks(chunks[:1], vectors[:1], "doc-b", "b.pdf")

        assert len(vs.get_all_chunks()) == 3
        only_a = vs.get_all_chunks(document_id="doc-a")
        assert {c["page_start"] for c in only_a} == {1, 2}

        hits = vs.query_similar([1.0] + [0.0] * 383, n_results=1, document_id="doc-a")
        assert hits[0]["text"] == "Total energy consumed" and hits[0]["document_id"] == "doc-a"

        vs.delete_document("doc-b")
        assert {c["document_id"] for c in vs.get_all_chunks()} == {"doc-a"}
    finally:
        if vs._client is not None:
            vs._client.close()
        monkeypatch.delenv("QDRANT_PATH", raising=False)
        importlib.reload(vectorstore)

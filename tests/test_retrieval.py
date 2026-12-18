"""Hybrid retrieval: lexical expansion, rank fusion and the structured boost."""

import importlib

import hybrid_retrieval as hr


def rec(chunk_id, text="plain text"):
    return {"chunk_id": chunk_id, "document_id": "d", "document_name": "r.pdf",
            "page_start": 1, "page_end": 1, "chunk_index": 0, "text": text}


def test_expand_lexical_query_adds_report_wording():
    tokens = hr.expand_lexical_query("female directors percent")
    for word in ["females", "women", "director", "percentage", "%"]:
        assert word in tokens


def test_structured_boost_needs_category_gender_and_percentage_together():
    q = "What percentage of the Board of Directors were female?"
    table = "Board of Directors 7 1 14.29% females"
    assert hr.structured_query_boost(q, table) > 0
    assert hr.structured_query_boost(q, "Board of Directors meeting held quarterly") == 0
    assert hr.structured_query_boost("What was total energy consumed?", table) == 0


def test_rrf_ranks_chunks_found_by_both_retrievers_first():
    records = [rec("a"), rec("b"), rec("c")]
    dense = [rec("a"), rec("b")]                 # dense: a, b
    bm25_scores = [0.1, 5.0, 3.0]                # bm25: b, c, a
    fused = hr.reciprocal_rank_fusion(dense, bm25_scores, records, use_structured_boost=False)
    assert fused[0]["chunk_id"] == "b"           # top-2 in both lists
    assert {item["chunk_id"] for item in fused} == {"a", "b", "c"}
    assert fused == sorted(fused, key=lambda x: x["score"], reverse=True)


def test_rrf_scores_match_formula():
    records = [rec("a")]
    fused = hr.reciprocal_rank_fusion([rec("a")], [1.0], records, alpha=0.5, k=60, use_structured_boost=False)
    assert abs(fused[0]["score"] - (0.5 / 61 + 0.5 / 61)) < 1e-12


def test_structured_boost_can_be_switched_off():
    q = "What percentage of the Board of Directors were female?"
    records = [rec("plain"), rec("table", "Board of Directors females 14.29%")]
    dense = [rec("plain"), rec("table")]
    bm25_scores = [2.0, 1.0]                      # both retrievers prefer "plain"
    with_boost = hr.reciprocal_rank_fusion(dense, bm25_scores, records, question=q, use_structured_boost=True)
    without = hr.reciprocal_rank_fusion(dense, bm25_scores, records, question=q, use_structured_boost=False)
    assert with_boost[0]["chunk_id"] == "table"
    assert without[0]["chunk_id"] == "plain"


def test_boost_default_follows_environment(monkeypatch):
    monkeypatch.setenv("STRUCTURED_BOOST", "0")
    module = importlib.reload(hr)
    assert module.STRUCTURED_BOOST_DEFAULT is False
    monkeypatch.setenv("STRUCTURED_BOOST", "1")
    module = importlib.reload(hr)
    assert module.STRUCTURED_BOOST_DEFAULT is True


def test_hybrid_search_returns_top_n_and_handles_empty_index(monkeypatch):
    records = [rec(f"c{i}", f"chunk {i} energy") for i in range(8)]
    monkeypatch.setattr(hr, "get_all_chunks", lambda collection, document_id: records)
    monkeypatch.setattr(hr, "embed_texts", lambda texts: [[0.0] * 3])
    monkeypatch.setattr(hr, "query_similar", lambda emb, n_results, collection_name, document_id: records[:n_results])
    assert len(hr.hybrid_search("energy", n_results=5)) == 5

    monkeypatch.setattr(hr, "get_all_chunks", lambda collection, document_id: [])
    assert hr.hybrid_search("energy") == []

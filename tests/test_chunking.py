"""Page-aware PDF extraction and chunking (ingest.py)."""

from ingest import chunk_pages, chunk_text, extract_pdf_pages


def test_chunk_text_uses_overlapping_windows():
    words = [f"w{i}" for i in range(1200)]
    chunks = chunk_text(" ".join(words), chunk_size=500, overlap=50)
    assert len(chunks) == 3                      # windows start at 0, 450, 900
    first, second = chunks[0].split(), chunks[1].split()
    assert len(first) == 500
    assert first[-50:] == second[:50]            # 50-word overlap between neighbours
    assert chunks[-1].split()[-1] == "w1199"     # nothing is dropped at the end


def test_chunk_text_handles_empty_and_short_text():
    assert chunk_text("") == []
    assert chunk_text("only five words in here") == ["only five words in here"]


def test_chunk_text_never_loops_when_overlap_exceeds_size():
    chunks = chunk_text("a b c d e f g", chunk_size=5, overlap=10)
    assert len(chunks) == 7                      # step falls back to 1 word


def test_chunk_pages_keeps_page_numbers_and_resets_index_per_page():
    pages = [(3, " ".join(["x"] * 600)), (4, "short page text")]
    chunks = chunk_pages(pages, chunk_size=500, overlap=50)
    assert [c["page_start"] for c in chunks] == [3, 3, 4]
    assert all(c["page_start"] == c["page_end"] for c in chunks)
    assert [c["chunk_index"] for c in chunks] == [0, 1, 0]


def test_extract_pdf_pages_returns_real_page_numbers_and_skips_empty_pages(pdf_factory):
    path = pdf_factory(["Total energy consumed 48,16,41,954", "", "Scope 1 emissions"])
    pages = extract_pdf_pages(str(path))
    assert [number for number, _ in pages] == [1, 3]
    assert "Total energy consumed" in pages[0][1]

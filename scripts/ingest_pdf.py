"""
Ingest a PDF from the command line (same steps as POST /ingest).

Usage (from the project root):
  python scripts/ingest_pdf.py path/to/report.pdf

Prints the document_id to pass to the evaluation scripts with --document-id.
"""

import argparse
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ingest import build_vector_store, chunk_pages, extract_pdf_pages  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest a PDF into the vector store.")
    parser.add_argument("pdf", help="path to the PDF")
    args = parser.parse_args()

    path = Path(args.pdf)
    if not path.exists() or path.suffix.lower() != ".pdf":
        print(f"Not a PDF file: {path}")
        return 1

    pages = extract_pdf_pages(str(path))
    if not pages:
        print("No extractable text found (is it a scanned PDF?).")
        return 1
    chunks = chunk_pages(pages)
    document_id = uuid.uuid4().hex
    print(f"Embedding {len(chunks)} chunks from {len(pages)} pages...")
    build_vector_store(chunks, document_id=document_id, document_name=path.name)
    print(f"Done. document_id = {document_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""
Retrieval benchmark: dense vs BM25 vs hybrid (with and without the structured boost).

Usage (from the project root, with the report already ingested):
  python evaluation/benchmark_retrieval.py
  python evaluation/benchmark_retrieval.py --dataset evaluation/heldout_questions.json \
      --document-id <id returned by /ingest>

A question counts as a hit when every evidence keyword appears in the top 5
retrieved chunks. MRR uses the rank of the first chunk that contains all of
them.
"""

import argparse
import json
import sys
from pathlib import Path

# Add project root so top-level backend modules are importable when this file is run directly.
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from embeddings import embed_texts  # noqa: E402
from hybrid_retrieval import build_bm25_index, expand_lexical_query, hybrid_search  # noqa: E402
from vectorstore import get_all_chunks, query_similar  # noqa: E402

EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = EVAL_DIR / "golden_questions.json"
TOP_K = 5


def evidence_matches(retrieved, keywords):
    if not keywords:
        return True
    blob = "\n".join(item.get("text", "") for item in retrieved).lower()
    return all(keyword.lower() in blob for keyword in keywords)


def relevant_rank(retrieved, keywords):
    if not keywords:
        return None
    for rank, item in enumerate(retrieved, start=1):
        text = item.get("text", "").lower()
        if all(keyword.lower() in text for keyword in keywords):
            return rank
    return None


def evaluate_run(results):
    """Recall@5 and MRR over answerable questions."""
    if not results:
        return {"recall_at_5": 0.0, "mrr": 0.0}
    hits = [item for item in results if item["evidence_found"]]
    reciprocal_ranks = [1.0 / item["relevant_rank"] for item in results if item["relevant_rank"] is not None]
    return {
        "recall_at_5": round(len(hits) / len(results), 4),
        "mrr": round(sum(reciprocal_ranks) / len(results), 4),
    }


def retrieve_dense(question, document_id):
    return query_similar(embed_texts([question])[0], n_results=TOP_K, document_id=document_id)


def retrieve_bm25(question, records):
    index = build_bm25_index(records)
    scores = index.get_scores(expand_lexical_query(question))
    order = sorted(range(len(records)), key=lambda i: scores[i], reverse=True)[:TOP_K]
    return [{**records[i], "score": float(scores[i])} for i in order]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=str(DEFAULT_DATASET), help="questions JSON file")
    ap.add_argument("--document-id", default=None, help="only search this ingested document")
    ap.add_argument("--output", default=None, help="results JSON path")
    return ap.parse_args()


def main():
    args = parse_args()
    dataset_path = Path(args.dataset)
    golden = json.loads(dataset_path.read_text(encoding="utf-8"))
    questions = [q for q in golden["questions"] if q["answerable"]]
    records = get_all_chunks(document_id=args.document_id)
    if not records:
        raise RuntimeError("No indexed chunks found. Ingest the report first.")

    runs = {"dense": [], "bm25": [], "hybrid_rrf": [], "hybrid_rrf_structured": []}

    for item in questions:
        question = item["question"]
        keywords = item.get("evidence_keywords", [])
        retrievers = {
            "dense": retrieve_dense(question, args.document_id),
            "bm25": retrieve_bm25(question, records),
            "hybrid_rrf": hybrid_search(
                question, n_results=TOP_K, alpha=0.5,
                document_id=args.document_id, use_structured_boost=False,
            ),
            "hybrid_rrf_structured": hybrid_search(
                question, n_results=TOP_K, alpha=0.5,
                document_id=args.document_id, use_structured_boost=True,
            ),
        }
        for name, retrieved in retrievers.items():
            runs[name].append({
                "id": item["id"],
                "question": question,
                "evidence_found": evidence_matches(retrieved, keywords),
                "relevant_rank": relevant_rank(retrieved, keywords),
                "retrieved": [
                    {
                        "chunk_id": x.get("chunk_id"),
                        "page_start": x.get("page_start"),
                        "score": round(float(x.get("score", 0.0)), 6),
                    }
                    for x in retrieved
                ],
            })

    summary = {name: evaluate_run(results) for name, results in runs.items()}
    payload = {
        "dataset": golden.get("dataset"),
        "dataset_file": dataset_path.name,
        "document_id": args.document_id,
        "questions": len(questions),
        "summary": summary,
        "runs": runs,
    }

    if args.output:
        output = Path(args.output)
    elif dataset_path.resolve() == DEFAULT_DATASET.resolve():
        output = EVAL_DIR / "results" / "retrieval_benchmark.json"
    else:
        output = EVAL_DIR / "results" / f"retrieval_benchmark_{dataset_path.stem}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Detailed results saved to: {output}")


if __name__ == "__main__":
    main()

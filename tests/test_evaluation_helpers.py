"""Scoring helpers used by the evaluation scripts."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "evaluation" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


run_evaluation = _load("run_evaluation")
benchmark = _load("benchmark_retrieval")


def test_answer_match_ignores_formatting_but_not_digits():
    assert run_evaluation.answer_matches("It was 48,16,41,954 GJ.", "48,16,41,954")
    assert not run_evaluation.answer_matches("It was 48,16,41,955 GJ.", "48,16,41,954")


def test_unanswerable_requires_exact_refusal():
    assert run_evaluation.answer_matches(run_evaluation.ABSTENTION_MESSAGE, None)
    assert not run_evaluation.answer_matches("I think about 5", None)


def test_relevant_rank_needs_all_keywords_in_one_chunk():
    retrieved = [{"text": "Total energy consumed"}, {"text": "Total energy consumed 48,16,41,954"}]
    keywords = ["Total energy consumed", "48,16,41,954"]
    assert benchmark.relevant_rank(retrieved, keywords) == 2
    assert benchmark.evidence_matches(retrieved, keywords)


def test_recall_and_mrr():
    results = [
        {"evidence_found": True, "relevant_rank": 1},
        {"evidence_found": True, "relevant_rank": 2},
        {"evidence_found": False, "relevant_rank": None},
        {"evidence_found": True, "relevant_rank": 4},
    ]
    summary = benchmark.evaluate_run(results)
    assert summary["recall_at_5"] == 0.75
    assert summary["mrr"] == round((1 + 0.5 + 0.25) / 4, 4)


def test_question_files_are_well_formed():
    import json
    for name in ["golden_questions.json", "hard_abstention_questions.json", "heldout_questions.template.json"]:
        data = json.loads((ROOT / "evaluation" / name).read_text(encoding="utf-8"))
        ids = [q["id"] for q in data["questions"]]
        assert len(ids) == len(set(ids)), name
        for q in data["questions"]:
            assert {"id", "question", "answerable", "evidence_keywords"} <= set(q), (name, q["id"])
            if not q["answerable"]:
                assert q.get("expected_answer") is None

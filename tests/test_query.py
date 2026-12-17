"""Answer generation guards (query.py): no context means no answer."""

import json
import sys
import types

import query


def test_no_retrieved_context_returns_unavailable_without_calling_a_model(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("LLM must not be called when nothing was retrieved")
    monkeypatch.setattr(query.ollama, "chat", boom)
    assert query.generate_answer("Any question?", []) == query.UNAVAILABLE


def _fake_groq(payload):
    class _Completions:
        def create(self, **kwargs):
            message = types.SimpleNamespace(content=json.dumps(payload))
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])

    class Groq:
        def __init__(self, api_key=None):
            self.chat = types.SimpleNamespace(completions=_Completions())

    return types.SimpleNamespace(Groq=Groq)


CONTEXT = [{"document_name": "r.pdf", "page_start": 35, "text": "Total energy consumed 48,16,41,954"}]


def test_model_saying_unsupported_becomes_the_standard_refusal(monkeypatch):
    monkeypatch.setattr(query, "LLM_PROVIDER", "groq")
    monkeypatch.setitem(sys.modules, "groq", _fake_groq({"answer": "maybe 50", "available": False}))
    assert query.generate_answer("Energy in FY 2019-20?", CONTEXT) == query.UNAVAILABLE


def test_supported_answer_is_returned(monkeypatch):
    monkeypatch.setattr(query, "LLM_PROVIDER", "groq")
    monkeypatch.setitem(sys.modules, "groq", _fake_groq({"answer": "48,16,41,954 GJ", "available": True}))
    assert query.generate_answer("Total energy?", CONTEXT) == "48,16,41,954 GJ"

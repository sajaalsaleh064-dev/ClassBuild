"""Shared data for the grounded-lesson, chat and app tests."""

from __future__ import annotations

from classbuild.llm import ChatText
from classbuild.models import validate_outline
from classbuild.rag import EmbeddingService, build_index, process_pdf
from tests.embedding_fakes import FakeEncoder
from tests.pdf_fixtures import python_pdf


def grounded_outline_data():
    """Lesson 1 matches the Python PDF; lesson 2 is about something the PDF never mentions."""
    return {
        "title": "Python Basics",
        "description": "A short introduction to programming with Python.",
        "difficulty": "Beginner",
        "learning_objectives": [
            "Write simple Python programs",
            "Use lists and tuples",
            "Understand dynamic typing",
        ],
        "lessons": [
            {
                "lesson_number": 1,
                "title": "Lists and Tuples",
                "description": "Mutable lists and immutable tuples as sequence types.",
                "learning_objectives": [
                    "Explain why a list is mutable",
                    "Explain why a tuple is immutable",
                ],
            },
            {
                "lesson_number": 2,
                "title": "Kubernetes Pods",
                "description": "How pods run containers in a cluster.",
                "learning_objectives": [
                    "Describe a pod",
                    "Describe a cluster",
                ],
            },
        ],
    }


def grounded_outline():
    return validate_outline(grounded_outline_data())


def fake_service(encoder=None):
    return EmbeddingService(model=encoder or FakeEncoder(), model_name="fake-model")


def python_document_and_index(service=None):
    service = service or fake_service()
    document = process_pdf("python.pdf", python_pdf())
    return document, build_index(document, service), service


def grounded_draft(source_ids_per_section, lesson_number=1, title="Lists and Tuples",
                   evidence_relevant=True):
    """A grounded draft as Groq would return it."""
    return {
        "lesson_number": lesson_number,
        "title": title,
        "evidence_relevant": evidence_relevant,
        "introduction": "Lists and tuples both store sequences of items.",
        "sections": [
            {
                "source_ids": list(ids),
                "heading": f"Part {i}",
                "explanation": f"Explanation {i} based on the PDF.",
                "example": f"items = [{i}, 2]\nrecord = ({i}, 2)",
            }
            for i, ids in enumerate(source_ids_per_section, start=1)
        ],
        "summary": "Lists can change; tuples cannot.",
        "exercises": [
            {"question": "Make a list and change an item.", "hint": "Use an index."},
            {"question": "Try to change a tuple item.", "hint": "Watch the error."},
        ],
    }


class FakeChatClient:
    """A GroqClient stand-in that supports history and chat()."""

    def __init__(self, *responses, model="openai/gpt-oss-20b"):
        self.responses = list(responses)
        self.calls = []
        self.model = model

    def _next(self):
        if not self.responses:
            raise AssertionError("FakeChatClient has no more responses queued")
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response

    def generate_json(self, prompt, schema, schema_name, system_prompt=None,
                      max_completion_tokens=None, reasoning_effort=None, history=None):
        self.calls.append({
            "kind": "json",
            "prompt": prompt,
            "schema": schema,
            "schema_name": schema_name,
            "system_prompt": system_prompt,
            "history": history,
            "max_completion_tokens": max_completion_tokens,
            "reasoning_effort": reasoning_effort,
        })
        return self._next()

    def chat(self, messages, max_completion_tokens=None, reasoning_effort=None):
        self.calls.append({
            "kind": "chat",
            "messages": messages,
            "max_completion_tokens": max_completion_tokens,
            "reasoning_effort": reasoning_effort,
        })
        response = self._next()
        if isinstance(response, str):
            return ChatText(text=response, finish_reason="stop")
        return response

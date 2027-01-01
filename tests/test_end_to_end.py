"""One test that runs the complete workflow through the real services (Step 12).

The steps follow the order a student uses the app. Only the outside boundaries
are faked: ScriptedGroq replaces Groq with prepared answers per schema name,
FakeEncoder replaces the embedding model, the network is blocked and files go
to a temporary folder. Details already covered by unit tests are not repeated;
this test checks the hand-over between the steps.
"""

import json
import shutil
import socket
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path
from unittest import mock

from classbuild.course_config import validate_course_config
from classbuild.export import course_filename, course_to_markdown
from classbuild.llm import ChatText
from classbuild.persistence import CourseStore, build_saved_course, new_course_id
from classbuild.rag import EmbeddingService, build_index, process_pdf, search
from classbuild.services import (
    CourseGenerator,
    GroundedLessonGenerator,
    LessonChatContext,
    LessonChatService,
    LessonGenerator,
    QuizGenerator,
    grade_quiz,
)
from classbuild.services.grounded_lesson_generator import select_evidence
from tests.embedding_fakes import FakeEncoder
from tests.fixtures import QUIZ_CORRECT_ANSWERS, valid_lesson, valid_quiz
from tests.grounding_fixtures import grounded_draft, grounded_outline_data
from tests.pdf_fixtures import python_pdf


class ScriptedGroq:
    """Prepared answers per schema name (generate_json) and for chat()."""

    model = "openai/gpt-oss-20b"

    def __init__(self, json_answers, chat_answers=()):
        self.json_answers = {name: list(answers) for name, answers in json_answers.items()}
        self.chat_answers = list(chat_answers)
        self.requests = defaultdict(list)

    def generate_json(self, prompt, schema, schema_name, system_prompt=None,
                      max_completion_tokens=None, reasoning_effort=None, history=None):
        self.requests[schema_name].append({"prompt": prompt, "history": history})
        answers = self.json_answers.get(schema_name)
        if not answers:
            raise AssertionError(f"no prepared answer for schema {schema_name!r}")
        return answers.pop(0)

    def chat(self, messages, max_completion_tokens=None, reasoning_effort=None):
        self.requests["chat"].append({"messages": messages})
        if not self.chat_answers:
            raise AssertionError("no prepared chat answer")
        return ChatText(text=self.chat_answers.pop(0), finish_reason="stop")

    @property
    def total_requests(self):
        return sum(len(r) for r in self.requests.values())

    def unused_answers(self):
        left = {name: len(a) for name, a in self.json_answers.items() if a}
        if self.chat_answers:
            left["chat"] = len(self.chat_answers)
        return left


def _no_network(*args, **kwargs):
    raise OSError("network access is blocked in the end-to-end test")


class EndToEndTest(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp(prefix="classbuild-e2e-"))
        self.addCleanup(shutil.rmtree, self.folder, True)
        for target in ("socket.socket.connect", "socket.create_connection"):
            patcher = mock.patch(target, _no_network)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_complete_workflow(self):
        outline_data = grounded_outline_data()
        lesson_2 = valid_lesson(2, "Kubernetes Pods")
        groq = ScriptedGroq(
            json_answers={
                "course_outline": [outline_data],
                "lesson_content": [lesson_2],
                "lesson_quiz": [valid_quiz(2, "Kubernetes Pods")],
                "grounded_lesson": [grounded_draft([["p1-c1"], ["p1-c1"]])],
                "pdf_answer": [{
                    "evidence_sufficient": True,
                    "answer": "A tuple is immutable, so its items cannot be changed [p1-c1].",
                    "source_ids": ["p1-c1"],
                }],
            },
            chat_answers=["Think of a tuple as a sealed envelope (chat-only words)."],
        )

        # 1. Course configuration -> outline
        config = validate_course_config("Python Basics", "Beginner", 2)
        outline = CourseGenerator(client=groq).generate_outline(config)
        self.assertEqual([l.title for l in outline.lessons], ["Lists and Tuples", "Kubernetes Pods"])

        # 2. Ordinary lesson -> quiz -> local grading
        lessons, quizzes = {}, {}
        lessons[2] = LessonGenerator(client=groq).generate_lesson(outline, 2)
        quizzes[2] = QuizGenerator(client=groq).generate_quiz(outline, 2, lessons[2])
        result = grade_quiz(quizzes[2], QUIZ_CORRECT_ANSWERS)
        self.assertEqual((result.correct_count, result.total_questions), (5, 5))
        self.assertIn("Kubernetes Pods", groq.requests["lesson_quiz"][0]["prompt"])

        # 3. PDF -> chunks -> index -> retrieval
        encoder = FakeEncoder()
        embeddings = EmbeddingService(model=encoder, model_name="fake-model")
        document = process_pdf("python.pdf", python_pdf())
        index = build_index(document, embeddings)
        self.assertEqual(index.size, document.chunk_count)
        results = search(index, document, "lists and tuples", embeddings)
        self.assertEqual(results[0].chunk_id, "p1-c1")
        self.assertTrue(select_evidence(results))

        # 4. Grounded lesson with valid citations
        grounded = GroundedLessonGenerator(client=groq, embedding_service=embeddings)
        lessons[1] = grounded.generate_lesson(outline, 1, document, index)
        self.assertTrue(lessons[1].is_grounded)
        self.assertEqual(lessons[1].grounding.document_fingerprint, document.fingerprint)
        self.assertIn('<passage id="p1-c1"', groq.requests["grounded_lesson"][0]["prompt"])

        # 5. Chat: a PDF question, then a follow-up that receives the history
        chat = LessonChatService(client=groq, embedding_service=embeddings)
        ctx = LessonChatContext.from_course(outline, 1, lessons[1], topic=config.topic)
        first = chat.answer(ctx, "What is the difference between lists and tuples?", (), document, index)
        self.assertEqual(first.answer.status, "answered")
        self.assertEqual(first.answer.cited_pages, [1])
        history = [first.question, first.answer]
        follow_up = chat.answer(ctx, "Why is that useful?", history)
        self.assertIn("sealed envelope", follow_up.answer.content)
        sent = groq.requests["chat"][0]["messages"]
        self.assertEqual([m["role"] for m in sent], ["system", "user", "assistant", "user"])
        self.assertEqual(sent[2]["content"], first.answer.content)

        # 6. Save to JSON (no secrets, chats or vectors) and load identical content
        store = CourseStore(self.folder)
        saved = build_saved_course(
            course_id=new_course_id(), topic=config.topic, outline=outline,
            lessons=lessons, quizzes=quizzes, selected_lesson=1,
        )
        path = store.save(saved)
        text = path.read_text(encoding="utf-8")
        for forbidden in ("gsk_", "Why is that useful?", "sealed envelope", "embedding", "[p1-c1]"):
            self.assertNotIn(forbidden, text)
        self.assertEqual(json.loads(text)["source_document"]["fingerprint"], document.fingerprint)
        loaded = store.load(saved.course_id)
        self.assertEqual(loaded.outline, outline)
        self.assertEqual(loaded.lessons_by_number(), lessons)
        self.assertEqual(loaded.quizzes_by_number(), quizzes)
        self.assertEqual(loaded.content_hash(), saved.content_hash())

        # 7. Markdown export from the loaded course
        markdown = course_to_markdown(
            loaded.outline, loaded.topic, loaded.lessons_by_number(), loaded.quizzes_by_number()
        )
        self.assertLess(markdown.index("## Lesson 1: Lists and Tuples"),
                        markdown.index("## Lesson 2: Kubernetes Pods"))
        self.assertIn("*Sources: p1-c1 (page 1)*", markdown)
        self.assertIn("## Answer Key", markdown)
        self.assertEqual(course_filename(loaded.outline.title), "python-basics.md")

        # 8. Exactly the expected Groq requests, and every prepared answer used
        self.assertEqual(
            {name: len(r) for name, r in groq.requests.items()},
            {"course_outline": 1, "lesson_content": 1, "lesson_quiz": 1,
             "grounded_lesson": 1, "pdf_answer": 1, "chat": 1},
        )
        self.assertEqual(groq.total_requests, 6)
        self.assertEqual(groq.unused_answers(), {})


if __name__ == "__main__":
    unittest.main()

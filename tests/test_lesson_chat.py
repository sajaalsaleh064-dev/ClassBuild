"""The lesson chatbot: lesson mode, PDF mode, history and thread keys."""

import unittest

from pydantic import ValidationError

from classbuild.llm import ChatText, RateLimitError
from classbuild.models import ChatMessage, SourceReference, validate_lesson
from classbuild.services import (
    ChatAnswerError,
    ChatInputError,
    LessonChatContext,
    LessonChatService,
    append_exchange,
    clear_thread,
    get_history,
    lesson_fingerprint,
    prune_chats,
    thread_key,
    valid_thread_keys,
)
from classbuild.services import lesson_chat as lc
from tests.fixtures import valid_lesson
from tests.grounding_fixtures import FakeChatClient, grounded_outline, python_document_and_index

QUESTION = "What is the difference between lists and tuples?"


def lesson_content(title="Lists and Tuples", number=1, summary="Lists can change; tuples cannot."):
    data = valid_lesson(number, title, sections=2)
    data["summary"] = summary
    return validate_lesson(data)


def make_context():
    return LessonChatContext.from_course(grounded_outline(), 1, lesson_content(), topic="Python")


def exchange(question, answer):
    return [ChatMessage(role="user", content=question), ChatMessage(role="assistant", content=answer)]


class ContextAndInputTests(unittest.TestCase):
    def test_context_from_course(self):
        ctx = make_context()
        self.assertEqual(ctx.lesson.title, "Lists and Tuples")
        self.assertEqual(ctx.topic, "Python")
        self.assertEqual(ctx.difficulty, "Beginner")

    def test_context_errors(self):
        outline = grounded_outline()
        with self.assertRaises(ChatInputError):
            LessonChatContext.from_course(outline, 9, lesson_content())
        with self.assertRaises(ChatInputError):
            LessonChatContext.from_course(outline, 1, None)
        with self.assertRaises(ChatInputError):
            LessonChatContext.from_course(outline, 2, lesson_content())

    def test_invalid_questions_never_reach_groq(self):
        client = FakeChatClient()
        service = LessonChatService(client=client)
        for question in ("", "   ", None, "x" * (lc.MAX_QUESTION_CHARS + 1)):
            with self.subTest(question=str(question)[:10]):
                with self.assertRaises(ChatInputError):
                    service.answer(make_context(), question)
        with self.assertRaises(ChatInputError):
            service.answer(None, QUESTION)
        self.assertEqual(client.calls, [])

    def test_question_is_trimmed(self):
        self.assertEqual(lc.validate_question("  Why?  "), "Why?")
        self.assertEqual(len(lc.validate_question("x" * lc.MAX_QUESTION_CHARS)), lc.MAX_QUESTION_CHARS)


class LessonModeTests(unittest.TestCase):
    def test_answer_uses_lesson_and_history(self):
        client = FakeChatClient("A list is mutable, a tuple is not.")
        service = LessonChatService(client=client)
        history = exchange("What is a list?", "A list stores items.")
        reply = service.answer(make_context(), QUESTION, history)
        self.assertEqual(reply.answer.content, "A list is mutable, a tuple is not.")
        self.assertEqual((reply.question.role, reply.answer.role), ("user", "assistant"))
        self.assertEqual(reply.answer.mode, "lesson")
        self.assertEqual(reply.answer.sources, [])

        messages = client.calls[0]["messages"]
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("Lesson 1: Lists and Tuples", messages[0]["content"])
        self.assertIn("Lists can change; tuples cannot.", messages[0]["content"])
        self.assertEqual(messages[1:3], [
            {"role": "user", "content": "What is a list?"},
            {"role": "assistant", "content": "A list stores items."},
        ])
        self.assertEqual(messages[-1], {"role": "user", "content": QUESTION})
        self.assertEqual(client.calls[0]["max_completion_tokens"], lc.MAX_COMPLETION_TOKENS)

    def test_service_does_not_modify_history(self):
        history = exchange("Q1", "A1")
        LessonChatService(client=FakeChatClient("A2")).answer(make_context(), "Q2", history)
        self.assertEqual(len(history), 2)

    def test_truncated_answer_flagged(self):
        client = FakeChatClient(ChatText(text="Partial answer", finish_reason="length"))
        reply = LessonChatService(client=client).answer(make_context(), QUESTION)
        self.assertTrue(reply.answer.truncated)

    def test_groq_errors_propagate(self):
        client = FakeChatClient(RateLimitError("Too many requests."))
        with self.assertRaises(RateLimitError):
            LessonChatService(client=client).answer(make_context(), QUESTION)


class HistoryTests(unittest.TestCase):
    def test_only_recent_turns_sent(self):
        history = []
        for i in range(10):
            history += exchange(f"Q{i}", f"A{i}")
        messages = lc.recent_history(history)
        self.assertEqual(len(messages), lc.MAX_HISTORY_TURNS * 2)
        self.assertEqual(messages[0], {"role": "user", "content": "Q4"})
        self.assertEqual(messages[-1], {"role": "assistant", "content": "A9"})

    def test_history_starts_with_a_question_and_is_shortened(self):
        history = [ChatMessage(role="assistant", content="orphan")] + exchange("Q", "A" * 5000)
        messages = lc.recent_history(history)
        self.assertEqual(messages[0]["role"], "user")
        self.assertLessEqual(len(messages[1]["content"]), lc.MAX_HISTORY_MESSAGE_CHARS + 2)
        self.assertEqual(lc.recent_history([]), [])
        self.assertEqual(lc.recent_history(None), [])


class PdfModeTests(unittest.TestCase):
    def setUp(self):
        self.document, self.index, self.service = python_document_and_index()

    def service_with(self, *responses):
        client = FakeChatClient(*responses)
        return LessonChatService(client=client, embedding_service=self.service), client

    def ask(self, service, question=QUESTION, history=()):
        return service.answer(make_context(), question, history, self.document, self.index)

    def test_cited_answer(self):
        service, client = self.service_with({
            "evidence_sufficient": True,
            "answer": "A list is mutable but a tuple is immutable [p1-c1].",
            "source_ids": ["p1-c1"],
        })
        reply = self.ask(service, history=exchange("Q", "A"))
        answer = reply.answer
        self.assertEqual((answer.mode, answer.status), ("pdf", "answered"))
        self.assertEqual([s.chunk_id for s in answer.sources], ["p1-c1"])
        self.assertEqual(answer.cited_pages, [1])
        self.assertEqual(answer.document_fingerprint, self.document.fingerprint)
        self.assertEqual(answer.sources[0].text, self.document.get_chunk("p1-c1").text)

        call = client.calls[0]
        self.assertEqual(call["schema_name"], "pdf_answer")
        self.assertIn('<passage id="p1-c1"', call["prompt"])
        self.assertIn(QUESTION, call["prompt"])
        self.assertEqual(call["history"], [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}])
        allowed = call["schema"]["properties"]["source_ids"]["items"]["enum"]
        self.assertIn("p1-c1", allowed)

    def test_inline_citations_count_as_sources(self):
        service, _ = self.service_with({
            "evidence_sufficient": True,
            "answer": "Tuples cannot be changed [p1-c1].",
            "source_ids": [],
        })
        self.assertEqual([s.chunk_id for s in self.ask(service).answer.sources], ["p1-c1"])

    def test_unrelated_question_skips_groq(self):
        service, client = self.service_with()
        reply = self.ask(service, "How do Kubernetes pods work?")
        self.assertEqual(reply.answer.status, "insufficient_evidence")
        self.assertEqual(reply.answer.content, lc.INSUFFICIENT_EVIDENCE_MESSAGE)
        self.assertEqual(reply.answer.sources, [])
        self.assertEqual(client.calls, [])

    def test_model_reports_insufficient_evidence(self):
        service, _ = self.service_with({"evidence_sufficient": False, "answer": "Not covered.", "source_ids": []})
        self.assertEqual(self.ask(service).answer.status, "insufficient_evidence")

    def test_answer_without_citations_is_insufficient(self):
        service, _ = self.service_with({"evidence_sufficient": True, "answer": "Lists change.", "source_ids": []})
        self.assertEqual(self.ask(service).answer.status, "insufficient_evidence")

    def test_unknown_ids_rejected(self):
        cases = [
            {"evidence_sufficient": True, "answer": "Text [p1-c1].", "source_ids": ["p7-c1"]},
            {"evidence_sufficient": True, "answer": "Text [p7-c1].", "source_ids": ["p1-c1"]},
        ]
        for response in cases:
            with self.subTest(response=response):
                service, _ = self.service_with(response)
                with self.assertRaises(ChatAnswerError):
                    with self.assertLogs("classbuild.services.lesson_chat", level="WARNING") if response["source_ids"] == ["p7-c1"] else _null():
                        self.ask(service)

    def test_uncited_page_mention_rejected(self):
        service, _ = self.service_with({
            "evidence_sufficient": True,
            "answer": "As page 7 explains, tuples are immutable [p1-c1].",
            "source_ids": ["p1-c1"],
        })
        with self.assertRaises(ChatAnswerError):
            self.ask(service)

    def test_missing_index(self):
        service, client = self.service_with()
        with self.assertRaises(ChatInputError):
            service.answer(make_context(), QUESTION, (), self.document, None)
        self.assertEqual(client.calls, [])

    def test_helpers(self):
        self.assertEqual(lc.mentioned_pages("See page 2, p. 3 and pages 4"), {2, 3, 4})
        source = SourceReference(chunk_id="p3-c1", source_filename="x.pdf", page_number=3,
                                 chunk_index=1, similarity=0.5, text="t")
        self.assertEqual(lc.readable_citations("Yes [p3-c1] [p9-c1].", [source]), "Yes [p. 3] [p9-c1].")


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class ChatMessageTests(unittest.TestCase):
    def source(self, chunk_id="p1-c1"):
        return SourceReference(chunk_id=chunk_id, source_filename="x.pdf", page_number=1,
                               chunk_index=1, similarity=0.5, text="t")

    def test_rules(self):
        ChatMessage(role="assistant", content="Text [p1-c1].", mode="pdf",
                    sources=[self.source()], document_fingerprint="fp")
        bad = [
            dict(role="user", content="Q", sources=[self.source()]),
            dict(role="assistant", content="A", status="insufficient_evidence"),
            dict(role="assistant", content="A", mode="pdf", sources=[self.source()]),
            dict(role="assistant", content="A", mode="pdf", document_fingerprint="fp"),
            dict(role="assistant", content="A [p2-c1]", mode="pdf", sources=[self.source()], document_fingerprint="fp"),
            dict(role="assistant", content="A", mode="pdf", sources=[self.source(), self.source()],
                 document_fingerprint="fp"),
            dict(role="assistant", content="A", mode="pdf", status="insufficient_evidence",
                 sources=[self.source()], document_fingerprint="fp"),
            dict(role="system", content="A"),
            dict(role="user", content="  "),
        ]
        for kwargs in bad:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValidationError):
                    ChatMessage(**kwargs)


class ThreadStateTests(unittest.TestCase):
    def test_keys_separate_modes_courses_and_versions(self):
        content = lesson_content()
        lesson_key = thread_key("course-a", content)
        pdf_key = thread_key("course-a", content, "fp1")
        self.assertFalse(lesson_key.is_pdf)
        self.assertTrue(pdf_key.is_pdf)
        self.assertNotEqual(lesson_key, pdf_key)
        self.assertNotEqual(lesson_key, thread_key("course-b", content))
        changed = lesson_content(summary="Different summary.")
        self.assertNotEqual(lesson_fingerprint(content), lesson_fingerprint(changed))
        self.assertNotEqual(lesson_key, thread_key("course-a", changed))
        self.assertEqual(len(lesson_fingerprint(content)), 16)

    def test_append_get_clear(self):
        chats = {}
        key = thread_key("c", lesson_content())
        question, answer = exchange("Q", "A")
        append_exchange(chats, key, question, answer)
        history = get_history(chats, key)
        self.assertEqual(history, [question, answer])
        history.append("junk")
        self.assertEqual(len(get_history(chats, key)), 2)
        with self.assertRaises(ValueError):
            append_exchange(chats, key, answer, question)
        self.assertEqual(len(get_history(chats, key)), 2)
        clear_thread(chats, key)
        self.assertEqual(get_history(chats, key), [])

    def test_prune(self):
        content = lesson_content()
        chats = {
            thread_key("c", content): ["lesson"],
            thread_key("c", content, "old-pdf"): ["old pdf"],
            thread_key("c", content, "new-pdf"): ["new pdf"],
            thread_key("other-course", content): ["other"],
        }
        valid = valid_thread_keys("c", {1: content}, "new-pdf")
        removed = prune_chats(chats, valid)
        self.assertEqual(len(removed), 2)
        self.assertEqual(sorted(v[0] for v in chats.values()), ["lesson", "new pdf"])
        self.assertEqual(valid_thread_keys(None, {1: content}, None), set())


if __name__ == "__main__":
    unittest.main()

"""Reliability (Step 10): bounded retries, redacted secrets and the audit rules.

The real Groq SDK is used with an in-memory HTTP server (httpx.MockTransport),
so these tests count the actual HTTP attempts the SDK makes, without any
network and without a real API key.
"""

import json
import os
import unittest
from unittest import mock

import groq
import httpx
from pydantic import ValidationError

from classbuild.config import DEFAULT_MAX_RETRIES, MAX_ALLOWED_RETRIES, get_settings
from classbuild.course_config import validate_course_config
from classbuild.llm import (
    AuthenticationError,
    GroqAPIError,
    GroqClient,
    GroqConnectionError,
    GroqServerError,
    GroqTimeoutError,
    ModelNotFoundError,
    RateLimitError,
    redact_secrets,
)
from classbuild.models import validate_lesson, validate_outline
from classbuild.services import (
    CourseGenerator,
    GroundedLessonGenerator,
    InsufficientEvidenceError,
    LessonValidationError,
    StructuredGenerationError,
    uncited_page_mentions,
)
from classbuild.services.structured_output import MAX_ATTEMPTS
from tests.fixtures import valid_lesson, valid_outline
from tests.grounding_fixtures import grounded_draft, grounded_outline, python_document_and_index

FAKE_KEY = "gsk_" + "A1b2C3d4" * 6  # looks like a real key, is not one


def completion(content, finish_reason="stop"):
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 0,
        "model": "openai/gpt-oss-20b",
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": finish_reason}
        ],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


def error_body(message, code=None):
    return {"error": {"message": message, "type": "invalid_request_error", "code": code}}


class FakeGroqServer:
    """Answers each HTTP request with the next scripted reply and counts requests.

    A reply is an int (status with a generic error), a (status, body) pair,
    an httpx exception to raise, or a dict (a 200 completion body).
    """

    def __init__(self, *replies, repeat_last=False):
        self.replies = list(replies)
        self.repeat_last = repeat_last
        self.requests = []

    def handler(self, request):
        self.requests.append(json.loads(request.content or b"{}"))
        if len(self.replies) > 1 or not self.repeat_last:
            if not self.replies:
                raise AssertionError("FakeGroqServer has no more replies")
            reply = self.replies.pop(0)
        else:
            reply = self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, int):
            return httpx.Response(reply, json=error_body(f"HTTP {reply}"))
        if isinstance(reply, tuple):
            status, body = reply
            return httpx.Response(status, json=body)
        return httpx.Response(200, json=reply)

    @property
    def count(self):
        return len(self.requests)


class TransportTestBase(unittest.TestCase):
    def setUp(self):
        sleep = mock.patch("time.sleep")  # no real back-off waits
        sleep.start()
        self.addCleanup(sleep.stop)

    def client(self, server, max_retries=None, env=None):
        real_groq = groq.Groq

        def factory(**kwargs):
            transport = httpx.MockTransport(server.handler)
            return real_groq(http_client=httpx.Client(transport=transport), **kwargs)

        environment = {"GROQ_API_KEY": FAKE_KEY, "GROQ_MAX_RETRIES": "", **(env or {})}
        with mock.patch.dict(os.environ, environment), mock.patch.object(groq, "Groq", factory):
            return GroqClient(max_retries=max_retries)


# --------------------------------------------------------------------------- #
# GROQ_MAX_RETRIES
# --------------------------------------------------------------------------- #
class RetrySettingTests(unittest.TestCase):
    def retries(self, value):
        with mock.patch.dict(os.environ, {"GROQ_MAX_RETRIES": value}):
            return get_settings().max_retries

    def test_default_and_clamping(self):
        self.assertEqual(DEFAULT_MAX_RETRIES, 1)
        self.assertEqual(MAX_ALLOWED_RETRIES, 3)
        self.assertEqual(self.retries(""), 1)
        self.assertEqual(self.retries("abc"), 1)
        self.assertEqual(self.retries("2"), 2)
        self.assertEqual(self.retries("0"), 0)
        self.assertEqual(self.retries("-4"), 0)
        self.assertEqual(self.retries("10"), 3)

    def test_setting_reaches_the_sdk(self):
        with mock.patch.dict(os.environ, {"GROQ_API_KEY": FAKE_KEY, "GROQ_MAX_RETRIES": "2"}):
            client = GroqClient()
        self.assertEqual(client.max_retries, 2)
        self.assertEqual(client._client.max_retries, 2)
        with mock.patch.dict(os.environ, {"GROQ_API_KEY": FAKE_KEY}):
            self.assertEqual(GroqClient(max_retries=0)._client.max_retries, 0)


# --------------------------------------------------------------------------- #
# SDK retries, counted at the HTTP level
# --------------------------------------------------------------------------- #
class SdkRetryTests(TransportTestBase):
    def test_temporary_errors_retried_once_by_default(self):
        for status in (408, 409, 429, 500, 502, 503, 504):
            with self.subTest(status=status):
                server = FakeGroqServer(status, completion("Hello"))
                self.assertEqual(self.client(server).generate("Hi"), "Hello")
                self.assertEqual(server.count, 2)

    def test_retries_stop_within_budget(self):
        for retries in (0, 1, 2, 3):
            with self.subTest(retries=retries):
                server = FakeGroqServer(503, repeat_last=True)
                with self.assertRaises(GroqServerError):
                    self.client(server, max_retries=retries).generate("Hi")
                self.assertEqual(server.count, retries + 1)

    def test_rate_limit_after_retry(self):
        server = FakeGroqServer(429, repeat_last=True)
        with self.assertRaises(RateLimitError):
            self.client(server).generate("Hi")
        self.assertEqual(server.count, 2)

    def test_client_errors_never_retried(self):
        cases = {400: GroqAPIError, 401: AuthenticationError, 403: AuthenticationError, 404: ModelNotFoundError}
        for status, error in cases.items():
            with self.subTest(status=status):
                server = FakeGroqServer(status, repeat_last=True)
                with self.assertRaises(error):
                    self.client(server, max_retries=3).generate("Hi")
                self.assertEqual(server.count, 1)

    def test_timeouts_give_a_clear_message(self):
        server = FakeGroqServer(httpx.ReadTimeout("slow"), repeat_last=True)
        with self.assertRaises(GroqTimeoutError) as ctx:
            self.client(server).generate("Hi")
        self.assertEqual(server.count, 2)
        self.assertIn("did not answer within", str(ctx.exception))

    def test_connection_errors(self):
        server = FakeGroqServer(httpx.ConnectError("down"), repeat_last=True)
        with self.assertRaises(GroqConnectionError) as ctx:
            self.client(server).generate("Hi")
        self.assertEqual(server.count, 2)
        self.assertIn("internet connection", str(ctx.exception))

    def test_environment_setting_used(self):
        server = FakeGroqServer(500, repeat_last=True)
        with self.assertRaises(GroqServerError):
            self.client(server, env={"GROQ_MAX_RETRIES": "0"}).generate("Hi")
        self.assertEqual(server.count, 1)


# --------------------------------------------------------------------------- #
# JSON retry x SDK retries: the combined request budget
# --------------------------------------------------------------------------- #
class RequestBudgetTests(TransportTestBase):
    def config(self):
        return validate_course_config("Python Basics", "Beginner", 3)

    def test_invalid_json_retried_once(self):
        server = FakeGroqServer(completion("{broken"), completion(json.dumps(valid_outline(3))))
        outline = CourseGenerator(client=self.client(server)).generate_outline(self.config())
        self.assertEqual(len(outline.lessons), 3)
        self.assertEqual(server.count, 2)

    def test_outline_worst_case_budget(self):
        # Every JSON attempt first fails temporarily, then returns broken JSON.
        server = FakeGroqServer(500, completion("{x"), 500, completion("{y"))
        with self.assertLogs("classbuild.services.course_generator", level="WARNING"):
            with self.assertRaises(StructuredGenerationError):
                CourseGenerator(client=self.client(server)).generate_outline(self.config())
        budget = MAX_ATTEMPTS * (1 + DEFAULT_MAX_RETRIES)
        self.assertEqual(server.count, budget)
        self.assertEqual(budget, 4)

    def test_permanent_error_is_not_multiplied(self):
        server = FakeGroqServer(401, repeat_last=True)
        with self.assertRaises(AuthenticationError):
            CourseGenerator(client=self.client(server, max_retries=3)).generate_outline(self.config())
        self.assertEqual(server.count, 1)

    def test_grounded_lesson_worst_case_budget(self):
        outline = grounded_outline()
        document, index, service = python_document_and_index()
        no_citations = completion(json.dumps(grounded_draft([[], []])))
        # Two drafts (citation retry) x two JSON attempts x (1 + 1 SDK retry).
        server = FakeGroqServer(
            500, completion("{a"), 500, no_citations,
            500, completion("{b"), 500, no_citations,
        )
        generator = GroundedLessonGenerator(client=self.client(server), embedding_service=service)
        with self.assertLogs("classbuild.services.grounded_lesson_generator", level="INFO"):
            with self.assertRaises(InsufficientEvidenceError) as ctx:
                generator.generate_lesson(outline, 1, document, index)
        self.assertEqual(ctx.exception.reason, "no_citations")
        self.assertEqual(server.count, 2 * MAX_ATTEMPTS * (1 + DEFAULT_MAX_RETRIES))


# --------------------------------------------------------------------------- #
# Secrets never appear in error messages
# --------------------------------------------------------------------------- #
class SecretRedactionTests(TransportTestBase):
    def test_redact_secrets(self):
        self.assertEqual(redact_secrets(f"bad key {FAKE_KEY}!"), "bad key [redacted]!")
        self.assertEqual(redact_secrets("nothing here"), "nothing here")
        self.assertEqual(redact_secrets(None), "")

    def test_api_error_message_is_redacted(self):
        server = FakeGroqServer((400, error_body(f"Invalid request for key {FAKE_KEY}")))
        with self.assertRaises(GroqAPIError) as ctx:
            self.client(server).generate("Hi")
        self.assertNotIn(FAKE_KEY, str(ctx.exception))
        self.assertIn("[redacted]", str(ctx.exception))

    def test_no_error_contains_the_key(self):
        for reply in (401, 403, 404, 429, 500, (400, error_body(f"{FAKE_KEY} rejected")),
                      httpx.ReadTimeout("t"), httpx.ConnectError("c")):
            with self.subTest(reply=reply):
                server = FakeGroqServer(reply, repeat_last=True)
                with self.assertRaises(Exception) as ctx:
                    self.client(server, max_retries=0).generate("Hi")
                self.assertNotIn(FAKE_KEY, str(ctx.exception))
                self.assertNotIn(FAKE_KEY, repr(ctx.exception))

    def test_app_messages_are_redacted(self):
        import importlib

        app = importlib.import_module("app")
        message = app._error_message(GroqAPIError(f"failed with {FAKE_KEY}"), "course outline")
        self.assertNotIn(FAKE_KEY, message)
        self.assertIn("[redacted]", message)


# --------------------------------------------------------------------------- #
# The two rules added after the Step 10 audit
# --------------------------------------------------------------------------- #
class AuditRuleTests(unittest.TestCase):
    def test_valid_outline_passes(self):
        validate_outline(valid_outline(3))

    def test_duplicate_lesson_title_rejected(self):
        for copy in ("Lesson 1 title", "  lesson 1   TITLE ", "LESSON 1 TITLE"):
            with self.subTest(copy=copy):
                data = valid_outline(3)
                data["lessons"][2]["title"] = copy
                with self.assertRaises(ValidationError) as ctx:
                    validate_outline(data)
                self.assertIn("Lesson titles must be different", str(ctx.exception))

    def grounded(self):
        outline = grounded_outline()
        document, index, service = python_document_and_index()
        return outline, document, index, service

    def test_uncited_page_mention_rejected(self):
        outline, document, index, service = self.grounded()
        draft = grounded_draft([["p1-c1"], ["p1-c1"]])
        draft["sections"][1]["explanation"] = "As page 7 of the PDF explains, tuples are immutable."

        class Client:
            model = "fake"
            calls = 0

            def generate_json(self, *args, **kwargs):
                Client.calls += 1
                return draft

        generator = GroundedLessonGenerator(client=Client(), embedding_service=service)
        with self.assertLogs("classbuild.services.grounded_lesson_generator", level="WARNING"):
            with self.assertRaises(LessonValidationError) as ctx:
                generator.generate_lesson(outline, 1, document, index)
        self.assertIn("page 7", "; ".join(ctx.exception.problems))
        self.assertEqual(Client.calls, 1)

    def test_cited_page_mention_accepted(self):
        outline, document, index, service = self.grounded()
        draft = grounded_draft([["p1-c1"], ["p1-c1"]])
        draft["introduction"] = "Page 1 of the PDF introduces lists and tuples."

        class Client:
            model = "fake"

            def generate_json(self, *args, **kwargs):
                return draft

        lesson = GroundedLessonGenerator(client=Client(), embedding_service=service).generate_lesson(
            outline, 1, document, index
        )
        self.assertEqual(uncited_page_mentions(lesson), [])

    def test_ordinary_lessons_may_mention_pages(self):
        data = valid_lesson()
        data["introduction"] = "Turn to page 12 of your notebook."
        self.assertEqual(uncited_page_mentions(validate_lesson(data)), [])


if __name__ == "__main__":
    unittest.main()

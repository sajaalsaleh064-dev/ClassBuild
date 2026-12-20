"""Tests for CourseGenerator, the one-retry rule and GroqClient.generate_json()."""

import unittest
from types import SimpleNamespace
from unittest import mock

import groq
import httpx

from classbuild.course_config import validate_course_config
from classbuild.llm import (
    AuthenticationError,
    EmptyResponseError,
    GroqAPIError,
    GroqClient,
    GroqServerError,
    InvalidJSONError,
    RateLimitError,
)
from classbuild.services import (
    CourseGenerator,
    OutlineValidationError,
    StructuredGenerationError,
)
from classbuild.services import course_generator as cg
from classbuild.services.structured_output import LOG_PREVIEW_CHARS, _UNSENT_KEYWORDS
from tests.fixtures import valid_outline


# --------------------------------------------------------------------------- #
# Helpers (reused by the lesson and quiz tests)
# --------------------------------------------------------------------------- #
class FakeClient:
    """Stands in for GroqClient. Returns (or raises) the next queued response."""

    def __init__(self, *responses, model="openai/gpt-oss-20b"):
        self.responses = list(responses)
        self.calls = []
        self.model = model

    def generate_json(self, prompt, schema, schema_name, system_prompt=None,
                      max_completion_tokens=None, reasoning_effort=None):
        self.calls.append({
            "prompt": prompt,
            "schema": schema,
            "schema_name": schema_name,
            "system_prompt": system_prompt,
            "max_completion_tokens": max_completion_tokens,
            "reasoning_effort": reasoning_effort,
        })
        if not self.responses:
            raise AssertionError("FakeClient has no more responses queued")
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response


def json_failure(category="json_validate_failed", failed_generation="{broken"):
    """An InvalidJSONError like the one Groq's json_validate_failed produces."""
    return InvalidJSONError(
        "The AI could not produce JSON that matches the schema.",
        category=category,
        failed_generation=failed_generation,
    )


def make_config(topic="Python Basics", difficulty="Beginner", lesson_count=3):
    return validate_course_config(topic, difficulty, lesson_count)


def fake_completion(content, finish_reason="stop"):
    """An object shaped like a Groq chat response."""
    message = SimpleNamespace(content=content)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=finish_reason)])


def groq_400(body):
    """A real groq.BadRequestError (HTTP 400)."""
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(400, request=request, json=body)
    return groq.BadRequestError("Bad request", response=response, body=body)


# --------------------------------------------------------------------------- #
class SuccessfulGenerationTests(unittest.TestCase):
    def test_success_on_first_attempt(self):
        client = FakeClient(valid_outline(4))
        outline = CourseGenerator(client).generate_outline(make_config(lesson_count=4))
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(len(outline.lessons), 4)

    def test_request_settings(self):
        client = FakeClient(valid_outline(3))
        CourseGenerator(client).generate_outline(make_config())
        call = client.calls[0]
        self.assertEqual(call["system_prompt"], cg.SYSTEM_PROMPT)
        self.assertEqual(call["max_completion_tokens"], 3000)
        self.assertEqual(call["reasoning_effort"], "low")
        self.assertEqual(call["schema_name"], "course_outline")

    def test_prompt_contains_request(self):
        client = FakeClient(valid_outline(4, "Intermediate"))
        CourseGenerator(client).generate_outline(
            make_config("Data Science", "Intermediate", 4)
        )
        prompt = client.calls[0]["prompt"]
        self.assertIn("Data Science", prompt)
        self.assertIn("Intermediate", prompt)
        self.assertIn("exactly 4", prompt)


class RetryTests(unittest.TestCase):
    def test_first_attempt_fails_second_succeeds(self):
        client = FakeClient(json_failure(), valid_outline(3))
        with self.assertLogs("classbuild.services.course_generator", level="WARNING"):
            outline = CourseGenerator(client).generate_outline(make_config())
        self.assertEqual(len(client.calls), 2)
        self.assertEqual(client.calls[0]["system_prompt"], cg.SYSTEM_PROMPT)
        self.assertEqual(client.calls[1]["system_prompt"], cg.RETRY_SYSTEM_PROMPT)
        self.assertEqual(len(outline.lessons), 3)

    def test_truncated_output_is_retried(self):
        client = FakeClient(json_failure(category="truncated"), valid_outline(3))
        with self.assertLogs("classbuild.services.course_generator", level="WARNING"):
            CourseGenerator(client).generate_outline(make_config())
        self.assertEqual(len(client.calls), 2)

    def test_both_attempts_fail(self):
        client = FakeClient(json_failure(), json_failure())
        with self.assertLogs("classbuild.services.course_generator", level="WARNING"):
            with self.assertRaises(StructuredGenerationError) as ctx:
                CourseGenerator(client).generate_outline(make_config())
        self.assertEqual(len(client.calls), 2)
        self.assertIn("after 2 attempts", str(ctx.exception))

    def test_log_preview_is_truncated(self):
        long_text = "x" * 5000
        client = FakeClient(json_failure(failed_generation=long_text), valid_outline(3))
        with self.assertLogs("classbuild.services.course_generator", level="WARNING") as logs:
            CourseGenerator(client).generate_outline(make_config())
        output = "\n".join(logs.output)
        self.assertIn("x" * LOG_PREVIEW_CHARS, output)
        self.assertNotIn("x" * (LOG_PREVIEW_CHARS + 1), output)

    def test_unrelated_errors_are_not_retried(self):
        errors = [
            AuthenticationError("bad key"),
            RateLimitError("slow down"),
            GroqServerError("server"),
            GroqAPIError("api"),
            EmptyResponseError("empty"),
        ]
        for error in errors:
            with self.subTest(error=type(error).__name__):
                client = FakeClient(error, valid_outline(3))
                with self.assertRaises(type(error)):
                    CourseGenerator(client).generate_outline(make_config())
                self.assertEqual(len(client.calls), 1)


class ValidationTests(unittest.TestCase):
    def test_wrong_lesson_count_rejected_without_retry(self):
        client = FakeClient(valid_outline(2), valid_outline(3))
        with self.assertLogs("classbuild.services.course_generator", level="WARNING"):
            with self.assertRaises(OutlineValidationError):
                CourseGenerator(client).generate_outline(make_config(lesson_count=3))
        self.assertEqual(len(client.calls), 1)

    def test_invalid_pydantic_data_rejected(self):
        missing = valid_outline()
        del missing["description"]
        bad_difficulty = valid_outline()
        bad_difficulty["difficulty"] = "Expert"
        empty_objective = valid_outline()
        empty_objective["learning_objectives"][0] = ""
        bad_numbers = valid_outline()
        bad_numbers["lessons"][2]["lesson_number"] = 5
        for data in (missing, bad_difficulty, empty_objective, bad_numbers):
            with self.subTest(data=data):
                client = FakeClient(data)
                with self.assertLogs("classbuild.services.course_generator", level="WARNING"):
                    with self.assertRaises(OutlineValidationError) as ctx:
                        CourseGenerator(client).generate_outline(make_config())
                self.assertTrue(ctx.exception.problems)

    def test_difficulty_mismatch_rejected(self):
        client = FakeClient(valid_outline(3, "Advanced"))
        with self.assertLogs("classbuild.services.course_generator", level="WARNING"):
            with self.assertRaises(OutlineValidationError):
                CourseGenerator(client).generate_outline(make_config(difficulty="Beginner"))


class SchemaTests(unittest.TestCase):
    def _walk(self, node):
        if isinstance(node, dict):
            yield node
            for key, value in node.items():
                if key in ("properties", "$defs"):
                    for sub in value.values():
                        yield from self._walk(sub)
                else:
                    yield from self._walk(value)
        elif isinstance(node, list):
            for item in node:
                yield from self._walk(item)

    def test_schema_is_strict_mode_friendly(self):
        schema = cg.outline_json_schema()
        self.assertIn("title", schema["properties"])  # a property called title is kept
        for node in self._walk(schema):
            if node.get("type") == "object":
                self.assertIs(node.get("additionalProperties"), False)
                self.assertEqual(set(node["required"]), set(node["properties"]))
            self.assertFalse(
                (set(node) - {"properties", "$defs"}) & _UNSENT_KEYWORDS,
                f"unsent keyword in {node}",
            )

    def test_build_prompt(self):
        self.assertIn("Machine Learning", cg.build_prompt(make_config("Machine Learning")))


class GenerateJsonTests(unittest.TestCase):
    def make_client(self, model="openai/gpt-oss-20b"):
        client = GroqClient(api_key="test-key", model=model, timeout_seconds=5)
        client._client = mock.MagicMock()
        return client

    def sent(self, client):
        return client._client.chat.completions.create.call_args.kwargs

    def test_strict_schema_mode_for_gpt_oss(self):
        client = self.make_client()
        client._client.chat.completions.create.return_value = fake_completion('{"a": 1}')
        self.assertEqual(client.generate_json("hi", {"type": "object"}, "test"), {"a": 1})
        response_format = self.sent(client)["response_format"]
        self.assertEqual(response_format["type"], "json_schema")
        self.assertTrue(response_format["json_schema"]["strict"])
        self.assertEqual(response_format["json_schema"]["name"], "test")

    def test_token_and_reasoning_settings_sent(self):
        client = self.make_client()
        client._client.chat.completions.create.return_value = fake_completion("{}")
        client.generate_json("hi", {}, "t", max_completion_tokens=1234, reasoning_effort="low")
        kwargs = self.sent(client)
        self.assertEqual(kwargs["max_completion_tokens"], 1234)
        self.assertEqual(kwargs["reasoning_effort"], "low")

    def test_reasoning_effort_skipped_for_non_reasoning_models(self):
        client = self.make_client("llama-3.3-70b-versatile")
        client._client.chat.completions.create.return_value = fake_completion("{}")
        client.generate_json("hi", {}, "t", reasoning_effort="low")
        self.assertNotIn("reasoning_effort", self.sent(client))

    def test_json_object_mode_for_other_models(self):
        client = self.make_client("llama-3.3-70b-versatile")
        client._client.chat.completions.create.return_value = fake_completion("{}")
        schema = {"type": "object", "properties": {"unique_field_name": {"type": "string"}}}
        client.generate_json("hi", schema, "t", system_prompt="Be nice.")
        kwargs = self.sent(client)
        self.assertEqual(kwargs["response_format"], {"type": "json_object"})
        self.assertIn("unique_field_name", kwargs["messages"][0]["content"])

    def test_json_validate_failed_is_recognized(self):
        client = self.make_client()
        client._client.chat.completions.create.side_effect = groq_400({
            "error": {
                "message": "Generated JSON does not match the expected schema.",
                "type": "invalid_request_error",
                "code": "json_validate_failed",
                "failed_generation": "{bad",
            }
        })
        with self.assertRaises(InvalidJSONError) as ctx:
            client.generate_json("hi", {}, "t")
        self.assertEqual(ctx.exception.category, "json_validate_failed")
        self.assertEqual(ctx.exception.failed_generation, "{bad")

    def test_other_400_is_not_a_json_failure(self):
        client = self.make_client()
        client._client.chat.completions.create.side_effect = groq_400({
            "error": {"message": "Something else", "code": "invalid_value"}
        })
        with self.assertRaises(GroqAPIError) as ctx:
            client.generate_json("hi", {}, "t")
        self.assertNotIsInstance(ctx.exception, InvalidJSONError)

    def test_truncated_output(self):
        client = self.make_client()
        client._client.chat.completions.create.return_value = fake_completion('{"a":', "length")
        with self.assertRaises(InvalidJSONError) as ctx:
            client.generate_json("hi", {}, "t")
        self.assertEqual(ctx.exception.category, "truncated")
        self.assertEqual(ctx.exception.finish_reason, "length")

    def test_invalid_json_raises(self):
        for text in ("{broken", "Here is your course!"):
            with self.subTest(text=text):
                client = self.make_client()
                client._client.chat.completions.create.return_value = fake_completion(text)
                with self.assertRaises(InvalidJSONError) as ctx:
                    client.generate_json("hi", {}, "t")
                self.assertEqual(ctx.exception.category, "invalid_json")

    def test_empty_response_raises(self):
        client = self.make_client()
        client._client.chat.completions.create.return_value = fake_completion("")
        with self.assertRaises(EmptyResponseError):
            client.generate_json("hi", {}, "t")

    def test_text_generation_unchanged(self):
        client = self.make_client()
        client._client.chat.completions.create.return_value = fake_completion("Hello!")
        self.assertEqual(client.generate("Say hello"), "Hello!")
        kwargs = self.sent(client)
        self.assertNotIn("response_format", kwargs)
        self.assertNotIn("reasoning_effort", kwargs)
        self.assertNotIn("max_completion_tokens", kwargs)
        self.assertEqual(kwargs["messages"], [{"role": "user", "content": "Say hello"}])


if __name__ == "__main__":
    unittest.main()

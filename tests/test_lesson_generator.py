"""Tests for the lesson schema in models/lesson.py and LessonGenerator."""

import unittest

from pydantic import ValidationError

from classbuild.llm import AuthenticationError, RateLimitError
from classbuild.models import validate_lesson, validate_outline
from classbuild.services import (
    LessonGenerator,
    LessonSelectionError,
    LessonValidationError,
    StructuredGenerationError,
)
from classbuild.services import lesson_generator as lg
from tests.fixtures import valid_lesson, valid_outline
from tests.test_course_generator import FakeClient, json_failure

REALISTIC_TITLES = [
    "Variables and Data Types",
    "Control Flow",
    "Functions",
    "Lists and Dictionaries",
    "Files and Errors",
]


def make_outline(lessons=3, difficulty="Beginner"):
    """An outline with realistic titles, for prompt checks."""
    data = valid_outline(lessons, difficulty)
    for lesson, title in zip(data["lessons"], REALISTIC_TITLES):
        lesson["title"] = title
    return validate_outline(data)


class LessonModelTests(unittest.TestCase):
    def test_valid_lesson_passes(self):
        for count in (2, 3, 4):
            with self.subTest(sections=count):
                lesson = validate_lesson(valid_lesson(sections=count))
                self.assertEqual(len(lesson.sections), count)

    def test_missing_fields_rejected(self):
        for field in ("lesson_number", "title", "introduction", "sections", "summary", "exercises"):
            with self.subTest(field=field):
                data = valid_lesson()
                del data[field]
                with self.assertRaises(ValidationError):
                    validate_lesson(data)
        for field in ("heading", "explanation", "example"):
            with self.subTest(section_field=field):
                data = valid_lesson()
                del data["sections"][0][field]
                with self.assertRaises(ValidationError):
                    validate_lesson(data)
        for field in ("question", "hint"):
            with self.subTest(exercise_field=field):
                data = valid_lesson()
                del data["exercises"][0][field]
                with self.assertRaises(ValidationError):
                    validate_lesson(data)

    def test_empty_text_rejected(self):
        data = valid_lesson()
        data["sections"][0]["example"] = "   "
        with self.assertRaises(ValidationError):
            validate_lesson(data)

    def test_section_and_exercise_counts(self):
        for count in (1, 5):
            with self.subTest(sections=count):
                with self.assertRaises(ValidationError):
                    validate_lesson(valid_lesson(sections=count))
        one = valid_lesson()
        one["exercises"] = one["exercises"][:1]
        three = valid_lesson()
        three["exercises"].append({"question": "Q3", "hint": "H3"})
        for data in (one, three):
            with self.assertRaises(ValidationError):
                validate_lesson(data)

    def test_wrong_lesson_number_rejected(self):
        with self.assertRaises(ValidationError):
            validate_lesson(valid_lesson(3, "Functions"), expected_lesson_number=2)

    def test_wrong_title_rejected(self):
        with self.assertRaises(ValidationError):
            validate_lesson(valid_lesson(2, "Loops"), expected_lesson_number=2,
                            expected_title="Control Flow")

    def test_title_match_ignores_case_and_spacing(self):
        lesson = validate_lesson(valid_lesson(2, "  control   FLOW "),
                                 expected_lesson_number=2, expected_title="Control Flow")
        self.assertEqual(lesson.lesson_number, 2)

    def test_extra_fields_rejected(self):
        data = valid_lesson()
        data["quiz"] = []
        with self.assertRaises(ValidationError):
            validate_lesson(data)


class LessonGeneratorTests(unittest.TestCase):
    def test_generates_selected_lesson(self):
        client = FakeClient(valid_lesson(2, "Control Flow"))
        lesson = LessonGenerator(client).generate_lesson(make_outline(), 2)
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(lesson.lesson_number, 2)
        self.assertEqual(lesson.title, "Control Flow")

    def test_prompt_contains_course_context(self):
        outline = make_outline()
        client = FakeClient(valid_lesson(2, "Control Flow"))
        LessonGenerator(client).generate_lesson(outline, 2)
        prompt = client.calls[0]["prompt"]
        self.assertIn(outline.title, prompt)
        self.assertIn(outline.learning_objectives[0], prompt)
        self.assertIn("Control Flow", prompt)
        self.assertIn("Variables and Data Types", prompt)
        self.assertIn("Functions", prompt)

    def test_request_settings(self):
        client = FakeClient(valid_lesson(2, "Control Flow"))
        LessonGenerator(client).generate_lesson(make_outline(), 2)
        call = client.calls[0]
        self.assertEqual(call["max_completion_tokens"], 4000)
        self.assertGreater(call["max_completion_tokens"], 3000)
        self.assertEqual(call["schema_name"], "lesson_content")
        self.assertEqual(call["system_prompt"], lg.SYSTEM_PROMPT)
        self.assertIn("sections", call["schema"]["properties"])

    def test_schema_pins_selected_lesson(self):
        client = FakeClient(valid_lesson(2, "Control Flow"))
        LessonGenerator(client).generate_lesson(make_outline(), 2)
        props = client.calls[0]["schema"]["properties"]
        self.assertEqual(props["lesson_number"]["enum"], [2])
        self.assertEqual(props["title"]["enum"], ["Control Flow"])

    def test_missing_outline(self):
        client = FakeClient()
        with self.assertRaises(LessonSelectionError):
            LessonGenerator(client).generate_lesson(None, 1)
        self.assertEqual(client.calls, [])

    def test_invalid_lesson_selection(self):
        for number in (0, 4, 99):
            with self.subTest(number=number):
                client = FakeClient()
                with self.assertRaises(LessonSelectionError):
                    LessonGenerator(client).generate_lesson(make_outline(), number)
                self.assertEqual(client.calls, [])

    def test_wrong_number_or_title_from_model_rejected(self):
        for data in (valid_lesson(3, "Control Flow"), valid_lesson(2, "Loops")):
            with self.subTest(data=(data["lesson_number"], data["title"])):
                client = FakeClient(data)
                with self.assertLogs("classbuild.services.lesson_generator", level="WARNING"):
                    with self.assertRaises(LessonValidationError):
                        LessonGenerator(client).generate_lesson(make_outline(), 2)

    def test_invalid_content_not_retried(self):
        client = FakeClient(valid_lesson(2, "Control Flow", sections=1),
                            valid_lesson(2, "Control Flow"))
        with self.assertLogs("classbuild.services.lesson_generator", level="WARNING"):
            with self.assertRaises(LessonValidationError):
                LessonGenerator(client).generate_lesson(make_outline(), 2)
        self.assertEqual(len(client.calls), 1)

    def test_structured_failure_retried_once_then_succeeds(self):
        client = FakeClient(json_failure(), valid_lesson(2, "Control Flow"))
        with self.assertLogs("classbuild.services.lesson_generator", level="WARNING"):
            lesson = LessonGenerator(client).generate_lesson(make_outline(), 2)
        self.assertEqual(len(client.calls), 2)
        self.assertEqual(client.calls[1]["system_prompt"], lg.RETRY_SYSTEM_PROMPT)
        self.assertEqual(lesson.lesson_number, 2)

    def test_structured_failure_twice(self):
        client = FakeClient(json_failure(), json_failure())
        with self.assertLogs("classbuild.services.lesson_generator", level="WARNING"):
            with self.assertRaises(StructuredGenerationError) as ctx:
                LessonGenerator(client).generate_lesson(make_outline(), 2)
        self.assertIn("lesson", str(ctx.exception))
        self.assertEqual(len(client.calls), 2)

    def test_auth_and_rate_limit_not_retried(self):
        for error in (AuthenticationError("bad key"), RateLimitError("slow")):
            with self.subTest(error=type(error).__name__):
                client = FakeClient(error, valid_lesson(2, "Control Flow"))
                with self.assertRaises(type(error)):
                    LessonGenerator(client).generate_lesson(make_outline(), 2)
                self.assertEqual(len(client.calls), 1)


if __name__ == "__main__":
    unittest.main()

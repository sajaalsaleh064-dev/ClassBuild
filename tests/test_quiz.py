"""Tests for the quiz schema, the local grader and QuizGenerator."""

import unittest

from pydantic import ValidationError

from classbuild.llm import AuthenticationError, RateLimitError
from classbuild.models import validate_lesson, validate_quiz
from classbuild.services import (
    QuizGenerator,
    QuizPrerequisiteError,
    QuizSubmissionError,
    QuizValidationError,
    StructuredGenerationError,
    grade_quiz,
)
from classbuild.services import quiz_generator as qg
from tests.fixtures import QUIZ_CORRECT_ANSWERS, valid_lesson, valid_quiz
from tests.test_course_generator import FakeClient, json_failure
from tests.test_lesson_generator import make_outline


def lesson2_content():
    """Realistic generated content for lesson 2."""
    data = valid_lesson(2, "Control Flow", sections=2)
    data["introduction"] = "Programs make decisions with if statements."
    data["sections"][0]["heading"] = "The if statement"
    data["sections"][0]["explanation"] = "An if statement runs code only when a condition is true."
    data["sections"][0]["example"] = "if age >= 18:\n    print('adult')"
    data["sections"][1]["heading"] = "The for loop"
    data["sections"][1]["explanation"] = "A for loop repeats code for each item."
    data["sections"][1]["example"] = "for n in range(3):\n    print(n)"
    data["summary"] = "Conditions choose a path; loops repeat work."
    return validate_lesson(data)


def make_quiz(lesson_number=1, lesson_title="Lesson 1 title"):
    """A validated Quiz built from the fixture."""
    return validate_quiz(valid_quiz(lesson_number, lesson_title))


class QuizModelTests(unittest.TestCase):
    def test_valid_quiz_passes(self):
        quiz = make_quiz()
        self.assertEqual(len(quiz.questions), 5)
        self.assertTrue(all(len(q.options) == 4 for q in quiz.questions))

    def test_four_or_six_questions_rejected(self):
        four = valid_quiz()
        four["questions"] = four["questions"][:4]
        six = valid_quiz()
        extra = dict(six["questions"][0], question="Question 6?")
        six["questions"].append(extra)
        for data in (four, six):
            with self.assertRaises(ValidationError):
                validate_quiz(data)

    def test_wrong_option_count_rejected(self):
        for options in (["A", "B", "C"], ["A", "B", "C", "D", "E"]):
            with self.subTest(options=options):
                data = valid_quiz()
                data["questions"][0]["options"] = options
                data["questions"][0]["correct_answer"] = 0
                with self.assertRaises(ValidationError):
                    validate_quiz(data)

    def test_invalid_correct_answer_rejected(self):
        for value in (-1, 4, 10, "2", 1.5, True, None):
            with self.subTest(value=value):
                data = valid_quiz()
                data["questions"][0]["correct_answer"] = value
                with self.assertRaises(ValidationError):
                    validate_quiz(data)

    def test_duplicate_options_rejected(self):
        for options in (["Yes", "No", "Yes", "Maybe"], ["Yes", "No", "yes ", "Maybe"]):
            with self.subTest(options=options):
                data = valid_quiz()
                data["questions"][0]["options"] = options
                with self.assertRaises(ValidationError):
                    validate_quiz(data)

    def test_empty_text_rejected(self):
        data = valid_quiz()
        data["questions"][0]["options"][2] = "  "
        with self.assertRaises(ValidationError):
            validate_quiz(data)
        data = valid_quiz()
        data["questions"][1]["explanation"] = ""
        with self.assertRaises(ValidationError):
            validate_quiz(data)

    def test_missing_fields_rejected(self):
        for field in ("lesson_number", "lesson_title", "questions"):
            with self.subTest(field=field):
                data = valid_quiz()
                del data[field]
                with self.assertRaises(ValidationError):
                    validate_quiz(data)
        for field in ("question", "options", "correct_answer", "explanation"):
            with self.subTest(question_field=field):
                data = valid_quiz()
                del data["questions"][0][field]
                with self.assertRaises(ValidationError):
                    validate_quiz(data)

    def test_duplicate_questions_rejected(self):
        data = valid_quiz()
        data["questions"][3]["question"] = " question 1? "
        with self.assertRaises(ValidationError):
            validate_quiz(data)

    def test_wrong_lesson_rejected(self):
        with self.assertRaises(ValidationError):
            validate_quiz(valid_quiz(3, "Functions"), expected_lesson_number=2,
                          expected_title="Control Flow")
        with self.assertRaises(ValidationError):
            validate_quiz(valid_quiz(2, "Functions"), expected_lesson_number=2,
                          expected_title="Control Flow")


class GradingTests(unittest.TestCase):
    def test_all_correct_is_100(self):
        result = grade_quiz(make_quiz(), QUIZ_CORRECT_ANSWERS)
        self.assertEqual(result.correct_count, 5)
        self.assertEqual(result.total_questions, 5)
        self.assertEqual(result.percentage, 100)

    def test_three_correct_is_60(self):
        answers = list(QUIZ_CORRECT_ANSWERS)
        answers[1] = (answers[1] + 1) % 4
        answers[4] = (answers[4] + 1) % 4
        result = grade_quiz(make_quiz(), answers)
        self.assertEqual(result.correct_count, 3)
        self.assertEqual(result.percentage, 60)
        wrong = [r.number for r in result.question_results if not r.is_correct]
        self.assertEqual(wrong, [2, 5])

    def test_zero_correct_is_0(self):
        answers = [(a + 1) % 4 for a in QUIZ_CORRECT_ANSWERS]
        result = grade_quiz(make_quiz(), answers)
        self.assertEqual(result.correct_count, 0)
        self.assertEqual(result.percentage, 0)

    def test_question_level_feedback(self):
        answers = list(QUIZ_CORRECT_ANSWERS)
        answers[0] = 3
        first = grade_quiz(make_quiz(), answers).question_results[0]
        self.assertFalse(first.is_correct)
        self.assertEqual(first.selected_text, "Option 1D")
        self.assertEqual(first.correct_text, "Option 1A")
        self.assertEqual(first.explanation, "Explanation for question 1.")

    def test_incomplete_submission_rejected(self):
        answers = list(QUIZ_CORRECT_ANSWERS)
        answers[1] = None
        answers[3] = None
        with self.assertRaises(QuizSubmissionError) as ctx:
            grade_quiz(make_quiz(), answers)
        self.assertEqual(ctx.exception.unanswered, [2, 4])
        self.assertIn("2, 4", str(ctx.exception))

    def test_invalid_answer_indices_rejected(self):
        for value in (-1, 4, "1", True, 1.0):
            with self.subTest(value=value):
                answers = list(QUIZ_CORRECT_ANSWERS)
                answers[0] = value
                with self.assertRaises(QuizSubmissionError):
                    grade_quiz(make_quiz(), answers)


class QuizGeneratorTests(unittest.TestCase):
    def test_generates_quiz_from_lesson_content(self):
        client = FakeClient(valid_quiz(2, "Control Flow"))
        quiz = QuizGenerator(client).generate_quiz(make_outline(), 2, lesson2_content())
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(quiz.lesson_number, 2)
        self.assertEqual(len(quiz.questions), 5)

    def test_prompt_uses_full_lesson_content(self):
        content = lesson2_content()
        client = FakeClient(valid_quiz(2, "Control Flow"))
        QuizGenerator(client).generate_quiz(make_outline(), 2, content)
        prompt = client.calls[0]["prompt"]
        self.assertIn(content.introduction, prompt)
        for section in content.sections:
            self.assertIn(section.heading, prompt)
            self.assertIn(section.explanation, prompt)
            self.assertIn(section.example, prompt)
        self.assertIn(content.summary, prompt)

    def test_prompt_rules(self):
        prompt = qg.SYSTEM_PROMPT
        for rule in ("exactly 5", "exactly 4 distinct options", "0 to 3", "explanation",
                     "only concepts taught", "understanding", "application", "No trick questions"):
            self.assertIn(rule, prompt)

    def test_schema_pins_lesson_and_answer_range(self):
        client = FakeClient(valid_quiz(2, "Control Flow"))
        QuizGenerator(client).generate_quiz(make_outline(), 2, lesson2_content())
        schema = client.calls[0]["schema"]
        self.assertEqual(schema["properties"]["lesson_number"]["enum"], [2])
        self.assertEqual(schema["properties"]["lesson_title"]["enum"], ["Control Flow"])
        answer = schema["$defs"]["Question"]["properties"]["correct_answer"]
        self.assertEqual(answer["enum"], [0, 1, 2, 3])
        self.assertEqual(client.calls[0]["schema_name"], "lesson_quiz")

    def test_prerequisites_checked_before_api_call(self):
        outline = make_outline()
        cases = [
            (None, 2, lesson2_content()),
            (outline, 9, lesson2_content()),
            (outline, 2, None),
            (outline, 1, lesson2_content()),  # content belongs to lesson 2
        ]
        for case in cases:
            with self.subTest(case=case[1:2]):
                client = FakeClient(valid_quiz(2, "Control Flow"))
                with self.assertRaises(QuizPrerequisiteError):
                    QuizGenerator(client).generate_quiz(*case)
                self.assertEqual(client.calls, [])

    def test_invalid_quiz_from_model_rejected(self):
        duplicate = valid_quiz(2, "Control Flow")
        duplicate["questions"][0]["options"] = ["A", "a", "B", "C"]
        wrong_lesson = valid_quiz(3, "Functions")
        for data in (duplicate, wrong_lesson):
            client = FakeClient(data)
            with self.assertLogs("classbuild.services.quiz_generator", level="WARNING"):
                with self.assertRaises(QuizValidationError):
                    QuizGenerator(client).generate_quiz(make_outline(), 2, lesson2_content())
            self.assertEqual(len(client.calls), 1)

    def test_structured_failure_retried_once(self):
        client = FakeClient(json_failure(), valid_quiz(2, "Control Flow"))
        with self.assertLogs("classbuild.services.quiz_generator", level="WARNING"):
            QuizGenerator(client).generate_quiz(make_outline(), 2, lesson2_content())
        self.assertEqual(len(client.calls), 2)
        self.assertEqual(client.calls[1]["system_prompt"], qg.RETRY_SYSTEM_PROMPT)

        client = FakeClient(json_failure(), json_failure())
        with self.assertLogs("classbuild.services.quiz_generator", level="WARNING"):
            with self.assertRaises(StructuredGenerationError):
                QuizGenerator(client).generate_quiz(make_outline(), 2, lesson2_content())
        self.assertEqual(len(client.calls), 2)

    def test_auth_and_rate_limit_not_retried(self):
        for error in (AuthenticationError("bad key"), RateLimitError("slow")):
            with self.subTest(error=type(error).__name__):
                client = FakeClient(error, valid_quiz(2, "Control Flow"))
                with self.assertRaises(type(error)):
                    QuizGenerator(client).generate_quiz(make_outline(), 2, lesson2_content())
                self.assertEqual(len(client.calls), 1)


if __name__ == "__main__":
    unittest.main()

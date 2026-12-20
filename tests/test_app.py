"""Run the real app.py with Streamlit's AppTest (no browser).

The generators are replaced by fakes, so these tests check the screen and the
session-state behaviour, not the AI.
"""

import unittest
from pathlib import Path
from unittest import mock

from streamlit.testing.v1 import AppTest

from classbuild.models import validate_lesson, validate_outline, validate_quiz
from classbuild.services import (
    CourseGenerator,
    LessonGenerator,
    QuizGenerator,
    StructuredGenerationError,
)
from tests.fixtures import QUIZ_CORRECT_ANSWERS, valid_lesson, valid_outline, valid_quiz

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = 30


# --------------------------------------------------------------------------- #
# Fake generators: return valid fixture data instantly
# --------------------------------------------------------------------------- #
def fake_generate(self, config):
    return validate_outline(valid_outline(config.lesson_count, config.difficulty))


def fake_lesson(self, outline, lesson_number):
    title = outline.lessons[lesson_number - 1].title
    return validate_lesson(valid_lesson(lesson_number, title))


def fake_quiz(self, outline, lesson_number, content):
    title = outline.lessons[lesson_number - 1].title
    return validate_quiz(valid_quiz(lesson_number, title))


class AppTestBase(unittest.TestCase):
    def setUp(self):
        self.outline_mock = mock.Mock(side_effect=fake_generate)
        self.lesson_mock = mock.Mock(side_effect=fake_lesson)
        self.quiz_mock = mock.Mock(side_effect=fake_quiz)

        def outline_method(gen_self, config):
            return self.outline_mock(gen_self, config)

        def lesson_method(gen_self, outline, number):
            return self.lesson_mock(gen_self, outline, number)

        def quiz_method(gen_self, outline, number, content):
            return self.quiz_mock(gen_self, outline, number, content)

        for target, name, func in (
            (CourseGenerator, "generate_outline", outline_method),
            (LessonGenerator, "generate_lesson", lesson_method),
            (QuizGenerator, "generate_quiz", quiz_method),
        ):
            patcher = mock.patch.object(target, name, func)
            patcher.start()
            self.addCleanup(patcher.stop)

    # ---- helpers --------------------------------------------------------- #
    def start(self):
        at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)
        at.run()
        self.assertFalse(at.exception, at.exception)
        return at

    def submit(self, at, topic="Python Basics", difficulty="Beginner", lessons=3):
        at.text_input[0].input(topic)
        at.radio[0].set_value(difficulty)
        at.slider[0].set_value(lessons)
        self.button(at, "Generate Course").click()
        at.run()
        self.assertFalse(at.exception, at.exception)
        return at

    def button(self, at, label, index=0):
        matches = [b for b in at.button if b.label == label]
        self.assertGreater(len(matches), index, f"no button '{label}'")
        return matches[index]

    def lesson_button(self, at, index=0):
        return self.button(at, "Generate Lesson Content", index)

    def new_course(self, at, **kwargs):
        return self.submit(at, **kwargs)

    def prefix(self, at, lesson_number=1):
        course_id = at.session_state["course_id"]
        attempts = at.session_state["quiz_attempts"] if "quiz_attempts" in at.session_state else {}
        return f"quiz_{course_id}_l{lesson_number}_a{attempts.get(lesson_number, 0)}"

    def open_quiz(self, at, lesson_index=0):
        self.lesson_button(at, lesson_index).click()
        at.run()
        self.button(at, "Generate Quiz").click()
        at.run()
        self.assertFalse(at.exception, at.exception)
        return at

    def quiz_radios(self, at, lesson_number=1):
        prefix = self.prefix(at, lesson_number)
        return [r for r in at.radio if r.key and r.key.startswith(prefix + "_q")]

    def answer(self, at, answers, lesson_number=1):
        for radio, value in zip(self.quiz_radios(at, lesson_number), answers):
            if value is not None:
                radio.set_value(value)
        self.button(at, "Submit Answers").click()
        at.run()
        self.assertFalse(at.exception, at.exception)
        return at

    def all_text(self, at):
        parts = []
        for kind in ("markdown", "success", "info", "warning", "error", "caption"):
            parts.extend(str(e.value) for e in getattr(at, kind))
        return "\n".join(parts)


class AppTests(AppTestBase):
    def test_invalid_topic_does_not_call_groq(self):
        at = self.start()
        self.submit(at, topic="   ")
        self.assertTrue(at.error)
        self.assertIn("topic", at.error[0].value.lower())
        self.outline_mock.assert_not_called()
        self.assertNotIn("course_outline", at.session_state)

    def test_valid_submit_generates_once_and_survives_reruns(self):
        at = self.start()
        self.submit(at, lessons=4)
        self.assertEqual(self.outline_mock.call_count, 1)
        self.assertEqual(len(at.expander), 4)
        at.run()
        at.run()
        self.assertEqual(self.outline_mock.call_count, 1)
        self.assertEqual(len(at.expander), 4)
        self.assertIn("Python Basics", [h.value for h in at.header])

    def test_failure_clears_stale_outline(self):
        at = self.start()
        self.submit(at)
        self.assertIn("course_outline", at.session_state)
        self.outline_mock.side_effect = StructuredGenerationError(
            "The AI couldn't produce a valid course outline after 2 attempts."
        )
        self.submit(at, topic="Another topic")
        self.assertNotIn("course_outline", at.session_state)
        self.assertEqual(len(at.expander), 0)
        self.assertTrue(at.error)

    def test_lessons_generated_individually_and_cached(self):
        at = self.start()
        self.submit(at)
        self.lesson_button(at, 0).click()
        at.run()
        self.assertEqual(self.lesson_mock.call_count, 1)
        # Lesson 1 is shown, so the remaining "Generate" buttons are for lessons 2 and 3.
        self.lesson_button(at, 0).click()
        at.run()
        self.assertEqual(self.lesson_mock.call_count, 2)
        numbers = [call.args[2] for call in self.lesson_mock.call_args_list]
        self.assertEqual(numbers, [1, 2])
        self.assertEqual(self.outline_mock.call_count, 1)
        self.assertEqual(set(at.session_state["lesson_contents"]), {1, 2})

    def test_new_course_clears_lessons(self):
        at = self.start()
        self.submit(at)
        self.lesson_button(at).click()
        at.run()
        self.assertEqual(len(at.session_state["lesson_contents"]), 1)
        self.new_course(at, topic="New topic")
        self.assertEqual(len(at.session_state["lesson_contents"]), 0)
        self.assertEqual(len([b for b in at.button if b.label == "Generate Lesson Content"]), 3)

    def test_failed_lesson_keeps_existing_content(self):
        at = self.start()
        self.submit(at)
        self.lesson_button(at).click()
        at.run()
        good = at.session_state["lesson_contents"][1]
        self.lesson_mock.side_effect = StructuredGenerationError("lesson failed")
        self.lesson_button(at).click()  # lesson 2
        at.run()
        self.assertFalse(at.exception)
        self.assertTrue(at.error)
        self.assertEqual(set(at.session_state["lesson_contents"]), {1})
        self.assertIs(at.session_state["lesson_contents"][1], good)

    def test_structured_generation_failure_shows_clear_error(self):
        self.outline_mock.side_effect = StructuredGenerationError(
            "The AI couldn't produce a valid course outline after 2 attempts. Please try again."
        )
        at = self.start()
        self.submit(at)
        self.assertFalse(at.exception)
        self.assertIn("after 2 attempts", at.error[0].value)


class QuizAppTests(AppTestBase):
    def test_generate_quiz_shows_unanswered_questions(self):
        at = self.start()
        self.submit(at)
        self.open_quiz(at)
        self.assertEqual(self.quiz_mock.call_count, 1)
        radios = self.quiz_radios(at)
        self.assertEqual(len(radios), 5)
        self.assertTrue(all(r.value is None for r in radios))
        self.assertNotIn("Explanation for question 1.", self.all_text(at))

    def test_submit_grades_locally_and_shows_feedback(self):
        at = self.start()
        self.submit(at)
        self.open_quiz(at)
        answers = list(QUIZ_CORRECT_ANSWERS)
        answers[1] = (answers[1] + 1) % 4
        answers[4] = (answers[4] + 1) % 4
        self.answer(at, answers)
        text = self.all_text(at)
        self.assertIn("3/5 · 60%", text)
        self.assertIn("✓", text)
        self.assertIn("✗", text)
        self.assertIn("Correct answer: Option 2B", text)
        self.assertIn("Explanation for question 1.", text)
        self.assertEqual(self.quiz_mock.call_count, 1)

    def test_incomplete_submission_is_rejected(self):
        at = self.start()
        self.submit(at)
        self.open_quiz(at)
        answers = list(QUIZ_CORRECT_ANSWERS)
        answers[1] = None
        answers[3] = None
        self.answer(at, answers)
        self.assertTrue(at.warning)
        self.assertIn("2, 4", at.warning[0].value)
        self.assertNotIn(1, at.session_state["quiz_results"])
        values = [r.value for r in self.quiz_radios(at)]
        self.assertEqual(values, answers)

    def test_try_again_keeps_questions_and_clears_answers(self):
        at = self.start()
        self.submit(at)
        self.open_quiz(at)
        self.answer(at, QUIZ_CORRECT_ANSWERS)
        self.assertIn("5/5 · 100%", self.all_text(at))
        quiz_before = at.session_state["quizzes"][1]
        self.button(at, "Try Again").click()
        at.run()
        radios = self.quiz_radios(at)
        self.assertEqual(len(radios), 5)
        self.assertTrue(all(r.value is None for r in radios))
        self.assertIs(at.session_state["quizzes"][1], quiz_before)
        self.assertEqual(at.session_state["quiz_attempts"][1], 1)
        self.assertEqual(self.quiz_mock.call_count, 1)

    def test_quizzes_are_per_lesson(self):
        at = self.start()
        self.submit(at)
        self.open_quiz(at, 0)
        self.answer(at, QUIZ_CORRECT_ANSWERS, lesson_number=1)
        self.lesson_button(at, 0).click()  # lesson 2
        at.run()
        self.button(at, "Generate Quiz").click()
        at.run()
        self.assertEqual(set(at.session_state["quizzes"]), {1, 2})
        self.assertEqual(set(at.session_state["quiz_results"]), {1})
        self.assertEqual(len(self.quiz_radios(at, 2)), 5)
        self.assertEqual(self.quiz_mock.call_count, 2)

    def test_new_course_clears_quiz_state(self):
        at = self.start()
        self.submit(at)
        self.open_quiz(at)
        self.answer(at, QUIZ_CORRECT_ANSWERS)
        self.button(at, "Try Again").click()
        at.run()
        self.new_course(at, topic="New topic")
        for key in ("quizzes", "quiz_results", "quiz_attempts"):
            state = at.session_state[key] if key in at.session_state else {}
            self.assertEqual(len(state), 0, key)

    def test_quiz_generation_failure(self):
        self.quiz_mock.side_effect = StructuredGenerationError("quiz failed")
        at = self.start()
        self.submit(at)
        self.open_quiz(at)
        self.assertTrue(at.error)
        self.assertIn(1, at.session_state["lesson_contents"])
        self.assertNotIn(1, at.session_state["quizzes"])
        self.assertTrue([b for b in at.button if b.label == "Generate Quiz"])


if __name__ == "__main__":
    unittest.main()

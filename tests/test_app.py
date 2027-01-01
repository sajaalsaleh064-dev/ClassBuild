"""Run the real app.py with Streamlit's AppTest (no browser).

The generators are replaced by fakes, so these tests check the screen and the
session-state behaviour, not the AI.
"""

import json
import os
import tempfile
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
from tests.embedding_fakes import FakeEncoder
from tests.fixtures import QUIZ_CORRECT_ANSWERS, valid_lesson, valid_outline, valid_quiz
from tests.grounding_fixtures import FakeChatClient, grounded_draft, grounded_outline_data
from tests.pdf_fixtures import make_pdf, python_pdf
from classbuild.persistence import CourseStore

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

        # ADDED (Stage 2): no model download and no real Groq client in the tests.
        self.encoder = FakeEncoder()
        self.groq = FakeChatClient()
        for target, value in (
            ("classbuild.rag.embeddings.load_model", lambda *args, **kwargs: self.encoder),
            ("classbuild.services.grounded_lesson_generator.GroqClient", lambda: self.groq),
            ("classbuild.services.lesson_chat.GroqClient", lambda: self.groq),
        ):
            patcher = mock.patch(target, value)
            patcher.start()
            self.addCleanup(patcher.stop)

        # ADDED (Stage 3): every app test saves into its own temporary folder.
        self.save_dir = tempfile.mkdtemp(prefix="classbuild-saves-")
        self.addCleanup(lambda: __import__("shutil").rmtree(self.save_dir, ignore_errors=True))
        patcher = mock.patch.dict(os.environ, {"MINICLASSBUILD_SAVE_DIR": self.save_dir})
        patcher.start()
        self.addCleanup(patcher.stop)

    # ---- helpers --------------------------------------------------------- #
    def start(self):
        at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)
        at.run()
        self.assertFalse(at.exception, at.exception)
        return at

    def submit(self, at, topic="Python Basics", difficulty="Beginner", lessons=3):
        # Widgets are found by label, because a loaded PDF adds its own widgets.
        self.by_label(at.text_input, "Course topic").input(topic)
        self.by_label(at.radio, "Difficulty").set_value(difficulty)
        self.by_label(at.slider, "Number of lessons").set_value(lessons)
        self.button(at, "Generate Course").click()
        at.run()
        self.assertFalse(at.exception, at.exception)
        return at

    def by_label(self, widgets, label, index=0):
        matches = [w for w in widgets if w.label == label]
        self.assertGreater(len(matches), index, f"no widget '{label}'")
        return matches[index]

    def lesson_expanders(self, at):
        return [e for e in at.expander if e.label.startswith("Lesson ")]

    def upload(self, at, name="python.pdf", data=None):
        at.file_uploader[0].set_value((name, python_pdf() if data is None else data, "application/pdf"))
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
        for kind in ("markdown", "success", "info", "warning", "error", "caption", "text"):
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
        self.assertEqual(len(self.lesson_expanders(at)), 4)
        at.run()
        at.run()
        self.assertEqual(self.outline_mock.call_count, 1)
        self.assertEqual(len(self.lesson_expanders(at)), 4)
        self.assertIn("Python Basics", [h.value for h in at.header])

    def test_failure_keeps_previous_course(self):
        # CHANGED (Step 10): a failed new request keeps the previous valid course.
        at = self.start()
        self.submit(at)
        self.lesson_button(at).click()
        at.run()
        previous = at.session_state["course_outline"]
        self.outline_mock.side_effect = StructuredGenerationError(
            "The AI couldn't produce a valid course outline after 2 attempts."
        )
        self.submit(at, topic="Another topic")
        self.assertTrue(at.error)
        self.assertIs(at.session_state["course_outline"], previous)
        self.assertEqual(len(self.lesson_expanders(at)), 3)
        self.assertIn(1, at.session_state["lesson_contents"])
        self.assertIn('previous course "Python Basics" is still shown', self.all_text(at))

    def test_invalid_topic_keeps_previous_course(self):
        at = self.start()
        self.submit(at)
        previous = at.session_state["course_outline"]
        self.submit(at, topic="  ")
        self.assertTrue(at.error)
        self.assertIs(at.session_state["course_outline"], previous)
        self.assertEqual(self.outline_mock.call_count, 1)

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


# --------------------------------------------------------------------------- #
# ADDED (Stage 2)
# --------------------------------------------------------------------------- #
def fake_grounded_course(self, config):
    return validate_outline(grounded_outline_data())


class PdfUploadAppTests(AppTestBase):
    def test_upload_shows_summary_and_survives_reruns(self):
        at = self.start()
        self.upload(at)
        self.assertIn("Extracted text from 2 of 2 page(s)", at.success[0].value)
        labels = [m.label for m in at.metric]
        self.assertEqual(labels, ["Pages", "Words", "Chunks"])
        self.assertEqual(at.metric[0].value, "2")
        self.assertIn("Chunk preview", [e.label for e in at.expander])
        document = at.session_state["pdf_document"]
        at.run()
        self.assertIs(at.session_state["pdf_document"], document)
        self.assertFalse(at.success)  # the "just processed" message is not repeated

    def test_invalid_pdf_shows_error(self):
        at = self.start()
        self.upload(at, "scan.pdf", make_pdf([None]))
        self.assertTrue(at.error)
        self.assertIn("No text could be extracted", at.error[0].value)
        self.assertNotIn("pdf_document", at.session_state)

    def test_removing_pdf_clears_state(self):
        at = self.start()
        self.upload(at)
        at.file_uploader[0].set_value(None)
        at.run()
        self.assertNotIn("pdf_document", at.session_state)
        self.assertFalse(at.metric)

    def test_course_form_still_works_with_pdf(self):
        at = self.start()
        self.upload(at)
        self.submit(at)
        self.assertEqual(len(self.lesson_expanders(at)), 3)
        self.assertEqual(
            at.session_state["course_material_fingerprint"], at.session_state["pdf_document"].fingerprint
        )
        self.assertIn("was generated while python.pdf was loaded", self.all_text(at))


class PdfSearchAppTests(AppTestBase):
    def search(self, at, query):
        self.by_label(at.text_input, "Search the PDF by meaning").input(query)
        self.button(at, "Search PDF").click()
        at.run()
        self.assertFalse(at.exception, at.exception)
        return at

    def test_search_shows_ranked_results(self):
        at = self.start()
        self.upload(at)
        self.search(at, "What is the difference between lists and tuples?")
        text = self.all_text(at)
        self.assertIn("Top results", text)
        self.assertIn("#1 · p1-c1 · page 1", text)
        self.assertIn("#3", text)
        self.assertIn("immutable", text)

    def test_index_built_once(self):
        at = self.start()
        self.upload(at)
        self.search(at, "lists and tuples")
        chunks = at.session_state["pdf_document"].chunk_count
        self.assertEqual(self.encoder.texts_encoded, chunks + 1)
        self.search(at, "dynamic typing")
        self.assertEqual(self.encoder.texts_encoded, chunks + 2)
        at.run()
        self.assertEqual(self.encoder.texts_encoded, chunks + 2)

    def test_empty_query_warns(self):
        at = self.start()
        self.upload(at)
        self.search(at, "   ")
        self.assertTrue(at.warning)
        self.assertEqual(self.encoder.texts_encoded, 0)

    def test_new_pdf_clears_results(self):
        at = self.start()
        self.upload(at)
        self.search(at, "lists and tuples")
        self.upload(at, "other.pdf", make_pdf(["Cooking with an oven and a recipe."]))
        self.assertNotIn("Top results", self.all_text(at))
        self.assertNotIn("pdf_search_index", at.session_state)


class GroundedLessonAppTests(AppTestBase):
    def setUp(self):
        super().setUp()
        self.outline_mock.side_effect = fake_grounded_course

    def prepare(self):
        at = self.start()
        self.upload(at)
        self.submit(at, lessons=2)
        self.by_label(at.checkbox, "Use Uploaded PDF as Reference").check()
        at.run()
        return at

    def test_checkbox_only_with_pdf_and_off_by_default(self):
        at = self.start()
        self.submit(at)
        self.assertFalse([c for c in at.checkbox if c.label == "Use Uploaded PDF as Reference"])
        self.upload(at)
        box = self.by_label(at.checkbox, "Use Uploaded PDF as Reference")
        self.assertFalse(box.value)

    def test_unchecked_uses_ordinary_generator(self):
        at = self.start()
        self.upload(at)
        self.submit(at)
        self.lesson_button(at).click()
        at.run()
        self.assertEqual(self.lesson_mock.call_count, 1)
        self.assertFalse(at.session_state["lesson_contents"][1].is_grounded)
        self.assertEqual(self.groq.calls, [])

    def test_grounded_lesson_shows_citations(self):
        at = self.prepare()
        self.groq.responses.append(grounded_draft([["p1-c1"], ["p1-c1"]]))
        self.lesson_button(at, 0).click()
        at.run()
        self.assertFalse(at.exception, at.exception)
        content = at.session_state["lesson_contents"][1]
        self.assertTrue(content.is_grounded)
        self.assertEqual(self.lesson_mock.call_count, 0)
        text = self.all_text(at)
        self.assertIn("Based on python.pdf · cited page(s): 1", text)
        self.assertIn("Sources: p1-c1 (p. 1)", text)
        self.by_label(at.checkbox, "Show passage text").check()
        at.run()
        self.assertIn("immutable", self.all_text(at))

    def test_low_evidence_offers_lesson_without_pdf(self):
        at = self.prepare()
        # Lesson 2 (Kubernetes Pods) is not in the Python PDF.
        self.lesson_button(at, 1).click()
        at.run()
        self.assertEqual(self.groq.calls, [])
        self.assertIn("Kubernetes Pods", self.all_text(at))
        self.button(at, "Generate Without PDF").click()
        at.run()
        self.assertEqual(self.lesson_mock.call_count, 1)
        content = at.session_state["lesson_contents"][2]
        self.assertFalse(content.is_grounded)
        self.assertFalse([b for b in at.button if b.label == "Generate Without PDF"])

    def test_replacing_pdf_removes_grounded_lessons(self):
        at = self.prepare()
        self.groq.responses.append(grounded_draft([["p1-c1"], ["p1-c1"]]))
        self.lesson_button(at, 0).click()
        at.run()
        self.assertIn(1, at.session_state["lesson_contents"])
        self.upload(at, "other.pdf", make_pdf(["Cooking with an oven and a recipe."]))
        self.assertNotIn(1, at.session_state["lesson_contents"])
        self.assertIn("were removed because their PDF is no longer loaded", self.all_text(at))


class LessonChatAppTests(AppTestBase):
    def setUp(self):
        super().setUp()
        self.outline_mock.side_effect = fake_grounded_course

    def lesson_with_chat(self, with_pdf=False):
        at = self.start()
        if with_pdf:
            self.upload(at)
        self.submit(at, lessons=2)
        self.lesson_button(at, 0).click()
        at.run()
        self.assertFalse(at.exception, at.exception)
        return at

    def ask(self, at, question, index=0):
        at.chat_input[index].set_value(question)
        at.run()
        self.assertFalse(at.exception, at.exception)
        return at

    def chats(self, at):
        return at.session_state["lesson_chats"] if "lesson_chats" in at.session_state else {}

    def test_chat_only_after_lesson(self):
        at = self.start()
        self.submit(at, lessons=2)
        self.assertEqual(len(at.chat_input), 0)
        self.lesson_button(at).click()
        at.run()
        self.assertEqual(len(at.chat_input), 1)

    def test_lesson_mode_answer_and_history(self):
        at = self.lesson_with_chat()
        self.groq.responses += ["A list is mutable.", "A tuple is immutable."]
        self.ask(at, "What is a list?")
        self.assertEqual([m.markdown[0].value for m in at.chat_message if m.name == "assistant"],
                         ["A list is mutable."])
        self.ask(at, "And a tuple?")
        self.assertEqual(len(at.chat_message), 4)
        messages = self.groq.calls[1]["messages"]
        self.assertEqual([m["role"] for m in messages], ["system", "user", "assistant", "user"])
        self.assertEqual(messages[1]["content"], "What is a list?")
        (history,) = self.chats(at).values()
        self.assertEqual(len(history), 4)

    def test_failed_answer_keeps_history_clean(self):
        at = self.lesson_with_chat()
        self.groq.responses.append(StructuredGenerationError("The AI failed."))
        self.ask(at, "What is a list?")
        self.assertTrue(at.error)
        self.assertEqual(sum(len(v) for v in self.chats(at).values()), 0)
        self.assertEqual(len(at.chat_message), 0)

    def test_clear_chat(self):
        at = self.lesson_with_chat()
        self.groq.responses.append("Answer.")
        self.ask(at, "Question?")
        self.button(at, "Clear Chat").click()
        at.run()
        self.assertEqual(len(at.chat_message), 0)
        self.assertFalse([b for b in at.button if b.label == "Clear Chat"])

    def test_pdf_mode_answer_with_page_citation(self):
        at = self.lesson_with_chat(with_pdf=True)
        self.by_label(at.toggle, "Answer from the uploaded PDF").set_value(True)
        at.run()
        self.groq.responses.append({
            "evidence_sufficient": True,
            "answer": "A tuple is immutable [p1-c1].",
            "source_ids": ["p1-c1"],
        })
        self.ask(at, "What is the difference between lists and tuples?")
        text = self.all_text(at)
        self.assertIn("A tuple is immutable [p. 1].", text)
        self.assertIn("Sources: page 1 (p1-c1, python.pdf)", text)
        keys = list(self.chats(at))
        self.assertEqual(len(keys), 1)
        self.assertTrue(keys[0].is_pdf)

    def test_pdf_mode_insufficient_evidence(self):
        at = self.lesson_with_chat(with_pdf=True)
        self.by_label(at.toggle, "Answer from the uploaded PDF").set_value(True)
        at.run()
        self.ask(at, "How do Kubernetes pods work?")
        self.assertEqual(self.groq.calls, [])
        self.assertIn("couldn't find enough relevant information", self.all_text(at))

    def test_modes_have_separate_threads(self):
        at = self.lesson_with_chat(with_pdf=True)
        self.groq.responses.append("Lesson answer.")
        self.ask(at, "What is a list?")
        self.assertEqual(len(at.chat_message), 2)
        self.by_label(at.toggle, "Answer from the uploaded PDF").set_value(True)
        at.run()
        self.assertEqual(len(at.chat_message), 0)
        self.by_label(at.toggle, "Answer from the uploaded PDF").set_value(False)
        at.run()
        self.assertEqual(len(at.chat_message), 2)

    def test_new_course_clears_chats(self):
        at = self.lesson_with_chat()
        self.groq.responses.append("Answer.")
        self.ask(at, "Question?")
        self.submit(at, topic="New topic", lessons=2)
        self.assertEqual(len(self.chats(at)), 0)


# --------------------------------------------------------------------------- #
# ADDED (Stage 3): Saved Courses panel and Markdown download
# --------------------------------------------------------------------------- #
class SaveLoadAppTests(AppTestBase):
    def saved_files(self):
        return sorted(Path(self.save_dir).glob("course-*.json"))

    def save(self, at, label=None):
        label = label or next(b.label for b in at.button if b.label in ("Save Course", "Update Saved Course"))
        self.button(at, label).click()
        at.run()
        self.assertFalse(at.exception, at.exception)
        return at

    def load(self, at, course_id=None):
        if course_id is not None:
            self.by_label(at.selectbox, "Saved courses").set_value(course_id)
        self.button(at, "Load Selected Course").click()
        at.run()
        self.assertFalse(at.exception, at.exception)
        return at

    def test_save_update_and_reopen_without_groq(self):
        at = self.start()
        self.submit(at)
        self.lesson_button(at).click()
        at.run()
        self.button(at, "Generate Quiz").click()
        at.run()
        self.save(at, "Save Course")
        self.assertIn("Course saved.", self.all_text(at))
        self.assertEqual(len(self.saved_files()), 1)
        self.assertIn("All changes are saved.", self.all_text(at))

        self.lesson_button(at).click()  # lesson 2
        at.run()
        self.assertIn("You have unsaved changes.", self.all_text(at))
        self.save(at, "Update Saved Course")
        self.assertIn("Saved course updated.", self.all_text(at))
        files = self.saved_files()
        self.assertEqual(len(files), 1)
        data = json.loads(files[0].read_text(encoding="utf-8"))
        self.assertEqual([l["lesson_number"] for l in data["lessons"]], [1, 2])
        self.assertEqual(len(data["quizzes"]), 1)

        calls = (self.outline_mock.call_count, self.lesson_mock.call_count, self.quiz_mock.call_count)
        fresh = self.start()  # a new browser session = a restarted app
        self.load(fresh)
        self.assertEqual(set(fresh.session_state["lesson_contents"]), {1, 2})
        self.assertEqual(set(fresh.session_state["quizzes"]), {1})
        self.assertEqual(fresh.session_state["course_outline"], at.session_state["course_outline"])
        self.assertEqual(fresh.session_state["lesson_contents"][1], at.session_state["lesson_contents"][1])
        self.assertEqual(
            (self.outline_mock.call_count, self.lesson_mock.call_count, self.quiz_mock.call_count), calls
        )
        self.assertEqual(self.groq.calls, [])

    def test_loading_resets_quiz_answers_and_chats(self):
        at = self.start()
        self.submit(at)
        self.open_quiz(at)
        self.save(at, "Save Course")
        self.answer(at, QUIZ_CORRECT_ANSWERS)
        self.groq.responses.append("An answer.")
        at.chat_input[0].set_value("A question?")
        at.run()
        old_id = at.session_state["course_id"]
        self.assertTrue(at.session_state["quiz_results"])
        self.assertTrue(at.session_state["lesson_chats"])

        self.load(at)
        self.assertNotEqual(at.session_state["course_id"], old_id)
        self.assertEqual(len(at.session_state["quiz_results"]) if "quiz_results" in at.session_state else 0, 0)
        self.assertEqual(len(at.session_state["lesson_chats"]) if "lesson_chats" in at.session_state else 0, 0)
        self.assertEqual(len(at.chat_message), 0)
        radios = self.quiz_radios(at)
        self.assertEqual(len(radios), 5)
        self.assertTrue(all(r.value is None for r in radios))

    def test_identical_titles_are_separate_saves(self):
        at = self.start()
        self.submit(at)
        self.save(at, "Save Course")
        self.submit(at)  # same title "Python Basics"
        self.save(at, "Save Course")
        self.assertEqual(len(self.saved_files()), 2)
        self.assertEqual(len(self.by_label(at.selectbox, "Saved courses").options), 2)

    def test_loaded_pdf_course_needs_the_same_pdf(self):
        self.outline_mock.side_effect = fake_grounded_course
        at = self.start()
        self.upload(at)
        self.submit(at, lessons=2)
        self.by_label(at.checkbox, "Use Uploaded PDF as Reference").check()
        at.run()
        self.groq.responses.append(grounded_draft([["p1-c1"], ["p1-c1"]]))
        self.lesson_button(at, 0).click()
        at.run()
        self.save(at, "Save Course")

        fresh = self.start()
        self.load(fresh)
        self.assertTrue(fresh.session_state["lesson_contents"][1].is_grounded)
        text = self.all_text(fresh)
        self.assertIn("Sources: p1-c1 (p. 1)", text)
        self.assertIn("shown as saved history", text)
        self.assertIn("Upload that PDF again", text)
        self.assertFalse([c for c in fresh.checkbox if c.label == "Use Uploaded PDF as Reference"])

        # A different file with the same name does not unlock PDF features.
        self.upload(fresh, "python.pdf", make_pdf(["A different document about cooking."]))
        self.assertIn("uploaded PDF is a different file", self.all_text(fresh))
        self.assertFalse([c for c in fresh.checkbox if c.label == "Use Uploaded PDF as Reference"])
        self.assertFalse([t for t in fresh.toggle if t.label == "Answer from the uploaded PDF"])
        self.assertIn(1, fresh.session_state["lesson_contents"])  # saved lesson kept

        # The original PDF unlocks them again.
        self.upload(fresh, "python.pdf", python_pdf())
        self.assertTrue([c for c in fresh.checkbox if c.label == "Use Uploaded PDF as Reference"])
        self.assertTrue([t for t in fresh.toggle if t.label == "Answer from the uploaded PDF"])

    def test_damaged_file_is_reported(self):
        at = self.start()
        self.submit(at)
        self.save(at, "Save Course")
        (Path(self.save_dir) / ("course-" + "0" * 32 + ".json")).write_text("{ broken", encoding="utf-8")
        at.run()
        self.assertFalse(at.exception)
        self.assertTrue(any("damaged" in w.value for w in at.warning))
        self.assertEqual(len(self.by_label(at.selectbox, "Saved courses").options), 1)

    def test_failed_save_is_reported_and_state_unchanged(self):
        at = self.start()
        self.submit(at)
        with mock.patch.object(CourseStore, "save", side_effect=OSError("disk full")):
            self.save(at, "Save Course")
        self.assertTrue(at.error)
        self.assertIn("could not be written", at.error[0].value)
        self.assertNotIn("saved_course_id", at.session_state)
        self.assertEqual(self.saved_files(), [])
        self.assertTrue([b for b in at.button if b.label == "Save Course"])

    def test_markdown_download_offered(self):
        at = self.start()
        self.submit(at)
        self.lesson_button(at).click()
        at.run()
        buttons = [b for b in at.get("download_button") if b.proto.label == "Download Course as Markdown"]
        self.assertEqual(len(buttons), 1)
        self.assertEqual(self.groq.calls, [])


if __name__ == "__main__":
    unittest.main()

"""The course store, the saved-course model and the Markdown export (Step 11).

Every test writes into its own temporary folder only.
"""

import json
import os
import shutil
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from pydantic import ValidationError

from classbuild.export import course_filename, course_to_markdown
from classbuild.models import validate_lesson, validate_outline, validate_quiz
from classbuild.persistence import (
    SAVE_DIR_ENV,
    SCHEMA_VERSION,
    CorruptedCourseFileError,
    CourseFileTooLargeError,
    CourseNotFoundError,
    CourseStore,
    InvalidCourseIdError,
    SavedCourse,
    UnsupportedSchemaVersionError,
    build_saved_course,
    new_course_id,
)
from classbuild.services import GroundedLessonGenerator
from tests.fixtures import valid_lesson, valid_outline, valid_quiz
from tests.grounding_fixtures import (
    FakeChatClient,
    grounded_draft,
    grounded_outline,
    python_document_and_index,
)


def make_course(course_id=None, lessons=(1,), quizzes=(1,), lesson_count=3, selected=None, **kwargs):
    outline = validate_outline(valid_outline(lesson_count))
    lesson_map = {n: validate_lesson(valid_lesson(n, f"Lesson {n} title")) for n in lessons}
    quiz_map = {n: validate_quiz(valid_quiz(n, f"Lesson {n} title")) for n in quizzes}
    return build_saved_course(
        course_id=course_id or new_course_id(),
        topic="Python Basics",
        outline=outline,
        lessons=lesson_map,
        quizzes=quiz_map,
        selected_lesson=selected,
        **kwargs,
    )


def grounded_course():
    outline = grounded_outline()
    document, index, service = python_document_and_index()
    generator = GroundedLessonGenerator(
        client=FakeChatClient(grounded_draft([["p1-c1"], ["p1-c1"]])), embedding_service=service
    )
    lesson = generator.generate_lesson(outline, 1, document, index)
    course = build_saved_course(
        course_id=new_course_id(), topic="Python", outline=outline, lessons={1: lesson}, quizzes={}
    )
    return course, document


class TempStoreTest(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp(prefix="classbuild-store-"))
        self.addCleanup(shutil.rmtree, self.folder, True)
        self.store = CourseStore(self.folder)


class StoreRoundTripTests(TempStoreTest):
    def test_save_and_load_identical(self):
        course = make_course(lessons=(1, 2), quizzes=(1,), selected=2)
        path = self.store.save(course)
        self.assertEqual(path.name, f"course-{course.course_id}.json")
        loaded = self.store.load(course.course_id)
        self.assertEqual(loaded, course)
        self.assertEqual(loaded.lessons_by_number()[2], course.lessons_by_number()[2])
        self.assertEqual(loaded.quizzes_by_number()[1], course.quizzes_by_number()[1])
        self.assertEqual(loaded.selected_lesson, 2)

    def test_grounded_citations_survive(self):
        course, document = grounded_course()
        self.assertEqual(course.source_document.fingerprint, document.fingerprint)
        self.store.save(course)
        loaded = self.store.load(course.course_id)
        lesson = loaded.lessons_by_number()[1]
        self.assertTrue(lesson.is_grounded)
        self.assertEqual(lesson.grounding, course.lessons[0].grounding)
        self.assertEqual(lesson.sections[0].source_ids, ["p1-c1"])

    def test_update_keeps_one_file_and_created_at(self):
        course = make_course()
        self.store.save(course)
        later = make_course(course_id=course.course_id, lessons=(1, 2), created_at=course.created_at)
        self.store.save(later)
        self.assertEqual(len(list(self.folder.glob("course-*.json"))), 1)
        loaded = self.store.load(course.course_id)
        self.assertEqual(len(loaded.lessons), 2)
        self.assertEqual(loaded.created_at, course.created_at)
        self.assertGreaterEqual(loaded.updated_at, course.updated_at)

    def test_list_newest_first_and_same_titles_separate(self):
        old = make_course()
        old = old.model_copy(update={"updated_at": old.updated_at - timedelta(hours=1),
                                     "created_at": old.created_at - timedelta(hours=1)})
        new = make_course(lessons=(1, 2), quizzes=())
        self.store.save(old)
        self.store.save(new)
        listing = self.store.list_courses()
        self.assertEqual([c.course_id for c in listing.courses], [new.course_id, old.course_id])
        self.assertEqual({c.title for c in listing.courses}, {"Python Basics"})
        summary = listing.courses[0]
        self.assertEqual((summary.lesson_count, summary.generated_lessons, summary.quiz_count), (3, 2, 0))
        self.assertFalse(summary.pdf_based)
        self.assertEqual(listing.problems, [])

    def test_missing_folder_and_missing_course(self):
        store = CourseStore(self.folder / "does-not-exist")
        self.assertEqual(store.list_courses().courses, [])
        with self.assertRaises(CourseNotFoundError):
            self.store.load(new_course_id())

    def test_folder_from_environment(self):
        with mock.patch.dict(os.environ, {SAVE_DIR_ENV: str(self.folder / "env")}):
            self.assertEqual(CourseStore().directory, self.folder / "env")
        with mock.patch.dict(os.environ, {SAVE_DIR_ENV: ""}):
            self.assertEqual(CourseStore().directory, Path("saved_courses"))


class StoreSafetyTests(TempStoreTest):
    def write_raw(self, course_id, text):
        path = self.folder / f"course-{course_id}.json"
        path.write_text(text, encoding="utf-8")
        return path

    def test_damaged_json(self):
        cid = new_course_id()
        self.write_raw(cid, '{"schema_version": 1, "course_id": ')
        with self.assertRaises(CorruptedCourseFileError) as ctx:
            self.store.load(cid)
        self.assertIn("damaged", str(ctx.exception))

    def test_invalid_content(self):
        course = make_course()
        data = course.model_dump(mode="json")
        data["outline"]["lessons"] = []
        self.write_raw(course.course_id, json.dumps(data))
        with self.assertRaises(CorruptedCourseFileError):
            self.store.load(course.course_id)

    def test_not_an_object(self):
        cid = new_course_id()
        self.write_raw(cid, "[1, 2, 3]")
        with self.assertRaises(CorruptedCourseFileError):
            self.store.load(cid)

    def test_unknown_schema_version(self):
        course = make_course()
        data = course.model_dump(mode="json")
        data["schema_version"] = 99
        self.write_raw(course.course_id, json.dumps(data))
        with self.assertRaises(UnsupportedSchemaVersionError):
            self.store.load(course.course_id)

    def test_file_name_must_match_id_inside(self):
        course = make_course()
        other = new_course_id()
        self.write_raw(other, json.dumps(course.model_dump(mode="json")))
        with self.assertRaises(CorruptedCourseFileError):
            self.store.load(other)

    def test_path_traversal_and_bad_ids(self):
        for bad in ("../../secret", "..", "", "ABC", "a" * 31, "g" * 32, "a" * 32 + "/x", None, 5):
            with self.subTest(bad=bad):
                with self.assertRaises(InvalidCourseIdError):
                    self.store.path_for(bad)
                with self.assertRaises(InvalidCourseIdError):
                    self.store.load(bad)

    def test_size_limit(self):
        small = CourseStore(self.folder, max_bytes=1000)
        with self.assertRaises(CourseFileTooLargeError):
            small.save(make_course(lessons=(1, 2, 3), quizzes=(1, 2, 3)))
        self.assertEqual(list(self.folder.iterdir()), [])
        course = make_course()
        self.store.save(course)
        with self.assertRaises(CourseFileTooLargeError):
            small.load(course.course_id)

    def test_atomic_write_leaves_old_file(self):
        course = make_course()
        path = self.store.save(course)
        before = path.read_bytes()
        updated = make_course(course_id=course.course_id, lessons=(1, 2))
        with mock.patch("classbuild.persistence.course_store.os.replace", side_effect=OSError("crash")):
            with self.assertRaises(OSError):
                self.store.save(updated)
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual([p.name for p in self.folder.iterdir()], [path.name])  # temp file removed

    def test_listing_reports_damaged_and_ignores_others(self):
        good = make_course()
        self.store.save(good)
        self.write_raw(new_course_id(), "{ broken")
        (self.folder / ".course-x.tmp").write_text("partial", encoding="utf-8")
        (self.folder / "notes.txt").write_text("hello", encoding="utf-8")
        (self.folder / "course-not-an-id.json").write_text("{}", encoding="utf-8")
        with self.assertLogs("classbuild.persistence.course_store", level="WARNING"):
            listing = self.store.list_courses()
        self.assertEqual([c.course_id for c in listing.courses], [good.course_id])
        self.assertEqual(len(listing.problems), 1)
        self.assertIn("damaged", listing.problems[0])


class SavedContentTests(TempStoreTest):
    def test_nothing_secret_or_private_is_saved(self):
        course, _ = grounded_course()
        with mock.patch.dict(os.environ, {"GROQ_API_KEY": "gsk_" + "x" * 40}):
            path = self.store.save(course)
        text = path.read_text(encoding="utf-8")
        data = json.loads(text)
        self.assertNotIn("gsk_", text)
        self.assertEqual(
            set(data),
            {"schema_version", "app", "course_id", "created_at", "updated_at", "topic", "difficulty",
             "outline", "lessons", "quizzes", "source_document", "selected_lesson"},
        )
        self.assertEqual(set(data["source_document"]), {"filename", "fingerprint"})
        for word in ("chat", "embedding", "answers", "api_key", "quiz_results"):
            self.assertNotIn(f'"{word}', text)
        self.assertEqual(data["schema_version"], SCHEMA_VERSION)

    def test_extra_fields_rejected(self):
        data = make_course().model_dump(mode="json")
        for field in ("chats", "api_key", "embeddings"):
            with self.subTest(field=field):
                bad = dict(data, **{field: []})
                with self.assertRaises(ValidationError):
                    SavedCourse.model_validate(bad)


class ConsistencyTests(unittest.TestCase):
    def data(self):
        return make_course(lessons=(1, 2), quizzes=(1,)).model_dump(mode="json")

    def assert_rejected(self, data):
        with self.assertRaises(ValidationError):
            SavedCourse.model_validate(data)

    def test_valid_course_passes(self):
        SavedCourse.model_validate(self.data())

    def test_lesson_not_in_outline(self):
        data = self.data()
        data["lessons"][1]["lesson_number"] = 9
        self.assert_rejected(data)

    def test_lesson_title_mismatch(self):
        data = self.data()
        data["lessons"][0]["title"] = "Something else"
        self.assert_rejected(data)

    def test_duplicate_lessons_and_quizzes(self):
        data = self.data()
        data["lessons"].append(data["lessons"][0])
        self.assert_rejected(data)
        data = self.data()
        data["quizzes"].append(data["quizzes"][0])
        self.assert_rejected(data)

    def test_quiz_without_lesson(self):
        data = self.data()
        data["quizzes"][0]["lesson_number"] = 3
        data["quizzes"][0]["lesson_title"] = "Lesson 3 title"
        self.assert_rejected(data)

    def test_selected_lesson_must_exist(self):
        data = self.data()
        data["selected_lesson"] = 7
        self.assert_rejected(data)

    def test_difficulty_and_timestamps(self):
        data = self.data()
        data["difficulty"] = "Advanced"
        self.assert_rejected(data)
        data = self.data()
        data["updated_at"] = (datetime.now(timezone.utc) - timedelta(days=3)).isoformat()
        self.assert_rejected(data)
        data = self.data()
        data["created_at"] = "2027-01-01T10:00:00"  # no time zone
        self.assert_rejected(data)

    def test_bad_course_id(self):
        data = self.data()
        data["course_id"] = "../../etc"
        self.assert_rejected(data)

    def test_grounded_lessons_need_matching_source_document(self):
        course, _ = grounded_course()
        data = course.model_dump(mode="json")
        SavedCourse.model_validate(data)
        missing = dict(data, source_document=None)
        self.assert_rejected(missing)
        other = dict(data, source_document={"filename": "python.pdf", "fingerprint": "f" * 64})
        self.assert_rejected(other)
        plain = self.data()
        plain["source_document"] = {"filename": "x.pdf", "fingerprint": "a" * 64}
        self.assert_rejected(plain)

    def test_content_hash_ignores_timestamps(self):
        course = make_course()
        later = course.model_copy(update={"updated_at": course.updated_at + timedelta(minutes=5)})
        self.assertEqual(course.content_hash(), later.content_hash())
        changed = make_course(course_id=course.course_id, lessons=(1, 2))
        self.assertNotEqual(course.content_hash(), changed.content_hash())

    def test_new_course_ids_are_random(self):
        ids = {new_course_id() for _ in range(20)}
        self.assertEqual(len(ids), 20)
        self.assertTrue(all(len(i) == 32 for i in ids))


class MarkdownExportTests(unittest.TestCase):
    def setUp(self):
        self.outline = validate_outline(valid_outline(3))
        self.lessons = {
            1: validate_lesson(valid_lesson(1, "Lesson 1 title")),
            2: validate_lesson(valid_lesson(2, "Lesson 2 title")),
        }
        self.quizzes = {1: validate_quiz(valid_quiz(1, "Lesson 1 title"))}

    def test_full_content_in_order(self):
        text = course_to_markdown(self.outline, "Python", self.lessons, self.quizzes)
        self.assertTrue(text.startswith("# Python Basics\n"))
        self.assertIn("**Topic:** Python", text)
        self.assertIn("## Course objectives", text)
        positions = [text.index(f"## Lesson {n}: Lesson {n} title") for n in (1, 2, 3)]
        self.assertEqual(positions, sorted(positions))
        self.assertIn("#### Section 1", text)
        self.assertIn("```\nx = 1\nprint(x)\n```", text)
        self.assertIn("Create a variable called age.", text)

    def test_ungenerated_lessons_are_noted(self):
        text = course_to_markdown(self.outline, None, self.lessons, self.quizzes)
        lesson3 = text[text.index("## Lesson 3"):]
        self.assertIn("*This lesson has not been generated yet.*", lesson3)

    def test_quiz_without_answers_and_separate_key(self):
        text = course_to_markdown(self.outline, None, self.lessons, self.quizzes)
        body, key = text.split("## Answer Key")
        self.assertIn("1. Question 1?", body)
        self.assertIn("   - A. Option 1A", body)
        self.assertNotIn("Explanation for question 1.", body)
        self.assertIn("1. **A** — Option 1A. Explanation for question 1.", key)
        self.assertIn("2. **B** — Option 2B.", key)

    def test_no_answer_key_without_quizzes(self):
        text = course_to_markdown(self.outline, None, self.lessons, {})
        self.assertNotIn("Answer Key", text)
        text = course_to_markdown(self.outline)
        self.assertEqual(text.count("has not been generated yet"), 3)

    def test_grounded_sources(self):
        course, _ = grounded_course()
        text = course_to_markdown(course.outline, course.topic, course.lessons_by_number(), {})
        self.assertIn("*Based on python.pdf · cited page(s): 1*", text)
        self.assertIn("*Sources: p1-c1 (page 1)*", text)
        self.assertIn("- p1-c1 · python.pdf · page 1", text)

    def test_safe_file_names(self):
        self.assertEqual(course_filename("Introduction to Python"), "introduction-to-python.md")
        self.assertEqual(course_filename("C++ & Rust: Part 2!"), "c-rust-part-2.md")
        self.assertEqual(course_filename("../../etc/passwd"), "etc-passwd.md")
        self.assertEqual(course_filename("Café Basics"), "cafe-basics.md")
        self.assertEqual(course_filename("مقدمة"), "course.md")
        self.assertEqual(course_filename(""), "course.md")
        self.assertLessEqual(len(course_filename("x" * 500)), 63)


if __name__ == "__main__":
    unittest.main()

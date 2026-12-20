"""Tests for the course outline schema in models/course.py (no AI involved)."""

import unittest

from pydantic import ValidationError

from classbuild.models import validate_outline
from tests.fixtures import copy_of, valid_outline


class ValidOutlineTests(unittest.TestCase):
    def test_valid_outline_passes(self):
        outline = validate_outline(valid_outline(3), expected_lesson_count=3)
        self.assertEqual([l.lesson_number for l in outline.lessons], [1, 2, 3])

    def test_whitespace_is_stripped(self):
        data = valid_outline()
        data["title"] = "  Python Basics  "
        self.assertEqual(validate_outline(data).title, "Python Basics")


class RejectedOutlineTests(unittest.TestCase):
    def assertInvalid(self, data, **kwargs):
        with self.assertRaises(ValidationError):
            validate_outline(data, **kwargs)

    def test_missing_course_field(self):
        for field in ("title", "description", "difficulty", "learning_objectives", "lessons"):
            with self.subTest(field=field):
                data = valid_outline()
                del data[field]
                self.assertInvalid(data)

    def test_missing_lesson_field(self):
        for field in ("lesson_number", "title", "description", "learning_objectives"):
            with self.subTest(field=field):
                data = valid_outline()
                del data["lessons"][0][field]
                self.assertInvalid(data)

    def test_empty_strings(self):
        data = valid_outline()
        data["title"] = "   "
        self.assertInvalid(data)
        data = valid_outline()
        data["lessons"][1]["title"] = ""
        self.assertInvalid(data)
        data = valid_outline()
        data["learning_objectives"][0] = " "
        self.assertInvalid(data)

    def test_invalid_difficulty(self):
        for value in ("Expert", "beginner", "", 1):
            with self.subTest(value=value):
                data = valid_outline()
                data["difficulty"] = value
                self.assertInvalid(data)

    def test_difficulty_must_match_request(self):
        self.assertInvalid(valid_outline(difficulty="Advanced"), expected_difficulty="Beginner")

    def test_wrong_lesson_count(self):
        self.assertInvalid(valid_outline(2), expected_lesson_count=3)
        self.assertInvalid(valid_outline(4), expected_lesson_count=3)

    def test_no_lessons(self):
        data = valid_outline()
        data["lessons"] = []
        self.assertInvalid(data)

    def test_nonsequential_lesson_numbers(self):
        for numbers in ([1, 3, 4], [0, 1, 2], [2, 1, 3], [1, 1, 2]):
            with self.subTest(numbers=numbers):
                data = valid_outline(3)
                for lesson, number in zip(data["lessons"], numbers):
                    lesson["lesson_number"] = number
                self.assertInvalid(data)

    def test_objective_counts(self):
        data = valid_outline()
        data["learning_objectives"] = data["learning_objectives"][:2]
        self.assertInvalid(data)
        data = valid_outline()
        data["learning_objectives"] = [f"Objective {i}" for i in range(6)]
        self.assertInvalid(data)
        data = valid_outline()
        data["lessons"][0]["learning_objectives"] = ["Only one"]
        self.assertInvalid(data)
        data = valid_outline()
        data["lessons"][0]["learning_objectives"] = ["a", "b", "c", "d"]
        self.assertInvalid(data)

    def test_wrong_types(self):
        data = valid_outline()
        data["lessons"][0]["lesson_number"] = "one"
        self.assertInvalid(data)
        data = valid_outline()
        data["lessons"][0]["lesson_number"] = "1"
        self.assertInvalid(data)
        data = valid_outline()
        data["learning_objectives"] = "not a list"
        self.assertInvalid(data)

    def test_extra_fields_rejected(self):
        data = valid_outline()
        data["invented"] = "value"
        self.assertInvalid(data)
        data = valid_outline()
        data["lessons"][0]["invented"] = "value"
        self.assertInvalid(data)

    def test_original_data_not_modified(self):
        data = valid_outline()
        data["title"] = "  Python Basics  "
        before = copy_of(data)
        validate_outline(data)
        self.assertEqual(data, before)


if __name__ == "__main__":
    unittest.main()

"""Ready-made, valid example data shaped like Groq's JSON.

Tests copy it and then break one thing on purpose.
"""

from __future__ import annotations

import copy


def valid_outline(lesson_count=3, difficulty="Beginner"):
    """A correct outline dictionary with that many lessons, numbered 1...N."""
    return {
        "title": "Python Basics",
        "description": "A short introduction to programming with Python.",
        "difficulty": difficulty,
        "learning_objectives": [
            "Write simple Python programs",
            "Use variables and data types",
            "Control program flow with conditions and loops",
        ],
        "lessons": [
            {
                "lesson_number": n,
                "title": f"Lesson {n} title",
                "description": f"What lesson {n} is about.",
                "learning_objectives": [
                    f"Objective A of lesson {n}",
                    f"Objective B of lesson {n}",
                ],
            }
            for n in range(1, lesson_count + 1)
        ],
    }


def valid_lesson(lesson_number=1, title="Lesson 1 title", sections=3):
    """A correct lesson dictionary with code examples and 2 exercises."""
    return {
        "lesson_number": lesson_number,
        "title": title,
        "introduction": "In this lesson you will learn the basics.",
        "sections": [
            {
                "heading": f"Section {i}",
                "explanation": f"Explanation of section {i}.",
                "example": f"x = {i}\nprint(x)",
            }
            for i in range(1, sections + 1)
        ],
        "summary": "You learned the basics.",
        "exercises": [
            {"question": "Create a variable called age.", "hint": "Use the = sign."},
            {"question": "Print the variable age.", "hint": "Use print()."},
        ],
    }


# The correct option index of each fixture question.
QUIZ_CORRECT_ANSWERS = [0, 1, 2, 3, 1]


def valid_quiz(lesson_number=1, lesson_title="Lesson 1 title"):
    """A correct 5-question quiz dictionary."""
    return {
        "lesson_number": lesson_number,
        "lesson_title": lesson_title,
        "questions": [
            {
                "question": f"Question {i + 1}?",
                "options": [f"Option {i + 1}{letter}" for letter in "ABCD"],
                "correct_answer": answer,
                "explanation": f"Explanation for question {i + 1}.",
            }
            for i, answer in enumerate(QUIZ_CORRECT_ANSWERS)
        ],
    }


def copy_of(data):
    """A deep copy, so one test's changes never leak into another."""
    return copy.deepcopy(data)

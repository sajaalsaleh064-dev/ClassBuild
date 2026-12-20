"""Score the user's answers locally in Python. Never calls Groq."""

from __future__ import annotations

from dataclasses import dataclass

from classbuild.models.quiz import OPTION_COUNT, Quiz


class QuizSubmissionError(ValueError):
    """The answers are incomplete or invalid.

    unanswered lists the missing question numbers (1-based).
    """

    def __init__(self, message: str, unanswered: list[int] | None = None):
        super().__init__(message)
        self.unanswered = list(unanswered or [])


@dataclass(frozen=True)
class QuestionResult:
    number: int
    question: str
    options: tuple
    selected_answer: int
    correct_answer: int
    is_correct: bool
    explanation: str

    @property
    def selected_text(self) -> str:
        return self.options[self.selected_answer]

    @property
    def correct_text(self) -> str:
        return self.options[self.correct_answer]


@dataclass(frozen=True)
class QuizResult:
    lesson_number: int
    correct_count: int
    total_questions: int
    percentage: float
    question_results: tuple


def _is_valid_index(value) -> bool:
    """True only for a real integer 0-3 (not True/False)."""
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and 0 <= value < OPTION_COUNT
    )


def grade_quiz(quiz: Quiz, answers) -> QuizResult:
    """Grade the answers (one option index per question, None = unanswered)."""
    answers = list(answers)
    total = len(quiz.questions)
    if len(answers) != total:
        raise QuizSubmissionError(
            f"Expected {total} answers, got {len(answers)}."
        )

    unanswered = [i + 1 for i, answer in enumerate(answers) if answer is None]
    if unanswered:
        raise QuizSubmissionError(
            "Please answer every question. Missing: "
            + ", ".join(str(n) for n in unanswered),
            unanswered,
        )

    invalid = [i + 1 for i, answer in enumerate(answers) if not _is_valid_index(answer)]
    if invalid:
        raise QuizSubmissionError(
            "Invalid answer for question(s): " + ", ".join(str(n) for n in invalid)
        )

    results = []
    for number, (question, answer) in enumerate(zip(quiz.questions, answers), start=1):
        results.append(
            QuestionResult(
                number=number,
                question=question.question,
                options=tuple(question.options),
                selected_answer=answer,
                correct_answer=question.correct_answer,
                is_correct=answer == question.correct_answer,
                explanation=question.explanation,
            )
        )

    correct = sum(1 for r in results if r.is_correct)
    return QuizResult(
        lesson_number=quiz.lesson_number,
        correct_count=correct,
        total_questions=total,
        percentage=correct / total * 100,
        question_results=tuple(results),
    )

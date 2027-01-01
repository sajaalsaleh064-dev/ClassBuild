"""The saved-course file format (Step 11).

A saved course is built from the existing outline, lesson and quiz models, so
every file is checked by the same rules as a freshly generated course, plus
rules that keep its parts consistent with each other.

What is never saved: the model has no field for API keys, chats, submitted
quiz answers, the PDF file or its embeddings, so they cannot be written.
schema_version lets a future version refuse or convert older files instead of
misreading them.
"""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from datetime import datetime, timezone
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from classbuild.models.course import CourseOutline, Difficulty, NonEmptyStr
from classbuild.models.lesson import LessonContent
from classbuild.models.quiz import Quiz

SCHEMA_VERSION = 1
APP_NAME = "Mini ClassBuild"
COURSE_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")


def new_course_id() -> str:
    """A random storage id (32 hex characters), never derived from the title."""
    return uuid.uuid4().hex


def _normalize(text: str) -> str:
    return " ".join(str(text).split()).casefold()


class SourceDocument(BaseModel):
    """The PDF a course's grounded lessons came from: name and fingerprint only."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    filename: NonEmptyStr
    fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")


class SavedCourse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = SCHEMA_VERSION
    app: Literal["Mini ClassBuild"] = APP_NAME
    course_id: str = Field(pattern=COURSE_ID_PATTERN.pattern)
    created_at: AwareDatetime
    updated_at: AwareDatetime
    topic: NonEmptyStr
    difficulty: Difficulty
    outline: CourseOutline
    lessons: list[LessonContent] = Field(default_factory=list)
    quizzes: list[Quiz] = Field(default_factory=list)
    source_document: SourceDocument | None = None
    selected_lesson: int | None = None

    @model_validator(mode="after")
    def check_consistency(self):
        outline_titles = {lesson.lesson_number: lesson.title for lesson in self.outline.lessons}

        if self.difficulty != self.outline.difficulty:
            raise ValueError("the course difficulty does not match the outline")
        if self.updated_at < self.created_at:
            raise ValueError("updated_at must not be earlier than created_at")

        lesson_numbers = [lesson.lesson_number for lesson in self.lessons]
        if len(lesson_numbers) != len(set(lesson_numbers)):
            raise ValueError("a lesson is saved more than once")
        for lesson in self.lessons:
            title = outline_titles.get(lesson.lesson_number)
            if title is None:
                raise ValueError(f"lesson {lesson.lesson_number} is not in the outline")
            if _normalize(lesson.title) != _normalize(title):
                raise ValueError(f"lesson {lesson.lesson_number} does not match its outline title")

        quiz_numbers = [quiz.lesson_number for quiz in self.quizzes]
        if len(quiz_numbers) != len(set(quiz_numbers)):
            raise ValueError("a quiz is saved more than once")
        for quiz in self.quizzes:
            if quiz.lesson_number not in lesson_numbers:
                raise ValueError(f"the quiz for lesson {quiz.lesson_number} has no saved lesson")
            if _normalize(quiz.lesson_title) != _normalize(outline_titles[quiz.lesson_number]):
                raise ValueError(f"the quiz for lesson {quiz.lesson_number} has the wrong title")

        grounded = [lesson for lesson in self.lessons if lesson.is_grounded]
        if grounded and self.source_document is None:
            raise ValueError("PDF-grounded lessons need a source_document")
        if not grounded and self.source_document is not None:
            raise ValueError("source_document is set but no lesson is PDF-grounded")
        for lesson in grounded:
            grounding = lesson.grounding
            if grounding.document_fingerprint != self.source_document.fingerprint:
                raise ValueError(
                    f"lesson {lesson.lesson_number} comes from a different PDF than source_document"
                )

        if self.selected_lesson is not None and self.selected_lesson not in outline_titles:
            raise ValueError(f"selected lesson {self.selected_lesson} is not in the outline")
        return self

    @property
    def title(self) -> str:
        return self.outline.title

    def lessons_by_number(self) -> dict[int, LessonContent]:
        return {lesson.lesson_number: lesson for lesson in self.lessons}

    def quizzes_by_number(self) -> dict[int, Quiz]:
        return {quiz.lesson_number: quiz for quiz in self.quizzes}

    def content_hash(self) -> str:
        """A hash of the content without timestamps, used to detect unsaved changes.

        selected_lesson is left out too: opening another lesson is not a change
        to the course content.
        """
        data = self.model_dump(mode="json", exclude={"created_at", "updated_at", "selected_lesson"})
        text = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_saved_course(
    *,
    course_id,
    topic,
    outline,
    lessons,
    quizzes,
    created_at=None,
    selected_lesson=None,
) -> SavedCourse:
    """Build a validated SavedCourse from session-state data.

    lessons and quizzes are the app's dictionaries keyed by lesson number.
    source_document is derived from the grounded lessons.
    """
    lesson_list = [lessons[n] for n in sorted(lessons)]
    quiz_list = [quizzes[n] for n in sorted(quizzes)]

    source_document = None
    grounded = [lesson for lesson in lesson_list if lesson.is_grounded]
    if grounded:
        first = grounded[0].grounding
        source_document = SourceDocument(
            filename=first.source_filename, fingerprint=first.document_fingerprint
        )

    now = datetime.now(timezone.utc)
    return SavedCourse(
        course_id=course_id,
        created_at=created_at or now,
        updated_at=now,
        topic=topic,
        difficulty=outline.difficulty,
        outline=outline,
        lessons=lesson_list,
        quizzes=quiz_list,
        source_document=source_document,
        selected_lesson=selected_lesson,
    )

"""Read and write saved courses as course-<id>.json files in one folder (Step 11).

Standard library plus Pydantic only: no database and no network.

Safe file handling:
- Ids must be 32 hex characters, so a value like ../../secret is rejected, and
  the resolved path must still be inside the folder.
- Titles are never used as file names, so two courses with the same title
  never overwrite each other.
- Saving writes a temporary file first and then replaces the target with
  os.replace(), so a crash never leaves a half-written course.
- Every file is validated when it is written and when it is read.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from pydantic import ValidationError

from classbuild.persistence.saved_course import (
    COURSE_ID_PATTERN,
    SCHEMA_VERSION,
    SavedCourse,
)

logger = logging.getLogger(__name__)

DEFAULT_SAVE_DIR = "saved_courses"
SAVE_DIR_ENV = "MINICLASSBUILD_SAVE_DIR"
MAX_COURSE_FILE_BYTES = 2 * 1024 * 1024  # 2 MB
FILE_PREFIX = "course-"
FILE_SUFFIX = ".json"


# --------------------------------------------------------------------------- #
# Errors (each message can be shown to the user as is)
# --------------------------------------------------------------------------- #
class CourseStorageError(Exception):
    """Base class for every saving / loading problem."""


class InvalidCourseIdError(CourseStorageError):
    pass


class CourseNotFoundError(CourseStorageError):
    pass


class CourseFileTooLargeError(CourseStorageError):
    pass


class CorruptedCourseFileError(CourseStorageError):
    pass


class UnsupportedSchemaVersionError(CourseStorageError):
    pass


# --------------------------------------------------------------------------- #
# Listing
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SavedCourseSummary:
    """One line of the saved-courses list."""

    course_id: str
    title: str
    topic: str
    difficulty: str
    lesson_count: int
    generated_lessons: int
    quiz_count: int
    pdf_based: bool
    source_filename: str | None
    updated_at: datetime

    @classmethod
    def from_course(cls, course: SavedCourse) -> "SavedCourseSummary":
        return cls(
            course_id=course.course_id,
            title=course.title,
            topic=course.topic,
            difficulty=course.difficulty,
            lesson_count=len(course.outline.lessons),
            generated_lessons=len(course.lessons),
            quiz_count=len(course.quizzes),
            pdf_based=course.source_document is not None,
            source_filename=course.source_document.filename if course.source_document else None,
            updated_at=course.updated_at,
        )


@dataclass(frozen=True)
class CourseListing:
    """Readable courses (newest first) plus one note per unreadable file."""

    courses: list[SavedCourseSummary] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# The store
# --------------------------------------------------------------------------- #
class CourseStore:
    def __init__(self, directory=None, max_bytes=MAX_COURSE_FILE_BYTES):
        if directory is None:
            directory = os.getenv(SAVE_DIR_ENV, "").strip() or DEFAULT_SAVE_DIR
        self.directory = Path(directory)
        self.max_bytes = max_bytes

    # ---- paths ---------------------------------------------------------- #
    def path_for(self, course_id) -> Path:
        """The only way a file name is built."""
        if not isinstance(course_id, str) or not COURSE_ID_PATTERN.fullmatch(course_id):
            raise InvalidCourseIdError("This is not a valid saved-course id.")
        folder = self.directory.resolve()
        path = (folder / f"{FILE_PREFIX}{course_id}{FILE_SUFFIX}").resolve()
        if path.parent != folder:
            raise InvalidCourseIdError("This is not a valid saved-course id.")
        return path

    # ---- writing -------------------------------------------------------- #
    def save(self, course: SavedCourse) -> Path:
        """Validate again, enforce the size limit and write atomically."""
        if not isinstance(course, SavedCourse):
            raise CorruptedCourseFileError("Only a valid saved course can be written.")
        try:
            data = course.model_dump(mode="json")
            SavedCourse.model_validate(data)  # validation on write
        except ValidationError as exc:
            raise CorruptedCourseFileError("The course is not valid and was not saved.") from exc

        text = json.dumps(data, ensure_ascii=False, indent=2)
        encoded = text.encode("utf-8")
        if len(encoded) > self.max_bytes:
            raise CourseFileTooLargeError(
                f"The course is too large to save (limit {self.max_bytes // (1024 * 1024)} MB)."
            )

        path = self.path_for(course.course_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(
            prefix=f".{path.stem}.", suffix=".tmp", dir=str(path.parent)
        )
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_name, path)
        except BaseException:
            try:
                os.unlink(temp_name)
            except OSError:
                pass
            raise
        return path

    # ---- reading -------------------------------------------------------- #
    def load(self, course_id) -> SavedCourse:
        """Size check -> JSON -> schema version -> validation -> id must match the file name."""
        path = self.path_for(course_id)
        if not path.is_file():
            raise CourseNotFoundError("This saved course no longer exists.")
        return self._read(path, expected_id=course_id)

    def _read(self, path: Path, expected_id: str) -> SavedCourse:
        name = path.name
        try:
            size = path.stat().st_size
        except OSError as exc:
            raise CourseNotFoundError(f"{name} could not be read.") from exc
        if size > self.max_bytes:
            raise CourseFileTooLargeError(f"{name} is larger than the {self.max_bytes // (1024 * 1024)} MB limit.")

        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CorruptedCourseFileError(f"{name} is damaged (not valid JSON).") from exc
        if not isinstance(data, dict):
            raise CorruptedCourseFileError(f"{name} is damaged (not a saved course).")

        version = data.get("schema_version")
        if version != SCHEMA_VERSION:
            raise UnsupportedSchemaVersionError(
                f"{name} uses format version {version!r}; this app reads version {SCHEMA_VERSION}."
            )

        try:
            course = SavedCourse.model_validate(data)
        except ValidationError as exc:
            raise CorruptedCourseFileError(f"{name} is damaged (its content is not valid).") from exc

        if course.course_id != expected_id:
            raise CorruptedCourseFileError(f"{name} does not match the course id stored inside it.")
        return course

    # ---- listing -------------------------------------------------------- #
    def list_courses(self) -> CourseListing:
        """Summaries of all readable files, newest first; unrelated files are ignored."""
        if not self.directory.is_dir():
            return CourseListing()
        courses, problems = [], []
        for path in sorted(self.directory.iterdir()):
            name = path.name
            if not (path.is_file() and name.startswith(FILE_PREFIX) and name.endswith(FILE_SUFFIX)):
                continue  # temporary and unrelated files
            course_id = name[len(FILE_PREFIX):-len(FILE_SUFFIX)]
            if not COURSE_ID_PATTERN.fullmatch(course_id):
                continue
            try:
                course = self._read(path, expected_id=course_id)
            except CourseStorageError as exc:
                logger.warning("Skipping saved course file %s: %s", name, type(exc).__name__)
                problems.append(str(exc))
                continue
            courses.append(SavedCourseSummary.from_course(course))
        courses.sort(key=lambda summary: summary.updated_at, reverse=True)
        return CourseListing(courses=courses, problems=problems)

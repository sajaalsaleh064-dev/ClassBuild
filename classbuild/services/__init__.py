"""Business logic: prompts, structured JSON requests and validation."""

from classbuild.services.chat_state import (
    ChatThreadKey,
    append_exchange,
    clear_thread,
    get_history,
    lesson_fingerprint,
    prune_chats,
    thread_key,
    valid_thread_keys,
)
from classbuild.services.course_generator import (
    CourseGenerator,
    OutlineValidationError,
)
from classbuild.services.grounded_lesson_generator import (
    MIN_PASSAGE_SIMILARITY,
    GroundedLessonGenerator,
    InsufficientEvidenceError,
    mentioned_pages,
    uncited_page_mentions,
)
from classbuild.services.lesson_chat import (
    INSUFFICIENT_EVIDENCE_MESSAGE,
    ChatAnswerError,
    ChatInputError,
    ChatReply,
    LessonChatContext,
    LessonChatService,
    readable_citations,
)
from classbuild.services.lesson_generator import (
    LessonGenerator,
    LessonSelectionError,
    LessonValidationError,
)
from classbuild.services.lesson_state import (
    remove_stale_grounded_lessons,
    stale_grounded_lessons,
)
from classbuild.services.quiz_generator import (
    QuizGenerator,
    QuizPrerequisiteError,
    QuizValidationError,
)
from classbuild.services.quiz_grader import (
    QuestionResult,
    QuizResult,
    QuizSubmissionError,
    grade_quiz,
)
from classbuild.services.structured_output import (
    ContentValidationError,
    CourseGenerationError,
    StructuredGenerationError,
)

__all__ = [
    "CourseGenerator",
    "OutlineValidationError",
    "LessonGenerator",
    "LessonSelectionError",
    "LessonValidationError",
    "QuizGenerator",
    "QuizPrerequisiteError",
    "QuizValidationError",
    "QuestionResult",
    "QuizResult",
    "QuizSubmissionError",
    "grade_quiz",
    "CourseGenerationError",
    "ContentValidationError",
    "StructuredGenerationError",
    "MIN_PASSAGE_SIMILARITY",
    "GroundedLessonGenerator",
    "mentioned_pages",
    "uncited_page_mentions",
    "InsufficientEvidenceError",
    "INSUFFICIENT_EVIDENCE_MESSAGE",
    "LessonChatService",
    "LessonChatContext",
    "ChatReply",
    "ChatInputError",
    "ChatAnswerError",
    "readable_citations",
    "ChatThreadKey",
    "lesson_fingerprint",
    "thread_key",
    "get_history",
    "append_exchange",
    "clear_thread",
    "valid_thread_keys",
    "prune_chats",
    "stale_grounded_lessons",
    "remove_stale_grounded_lessons",
]

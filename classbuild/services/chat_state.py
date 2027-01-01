"""Chat histories stored in a dictionary keyed by ChatThreadKey.

The key changes when anything the conversation depends on changes: another
course (course_id), a regenerated lesson (lesson_fingerprint), or PDF mode with
another file (document_fingerprint; None in lesson mode). Lesson-mode and
PDF-mode chats are therefore separate, and replacing the PDF prunes only PDF
threads. Only complete exchanges are appended, so a failed request never
leaves a question without an answer in the history.
"""

from __future__ import annotations

import hashlib
from typing import NamedTuple

from classbuild.models.chat import ChatMessage
from classbuild.models.lesson import LessonContent


class ChatThreadKey(NamedTuple):
    course_id: str
    lesson_number: int
    lesson_fingerprint: str
    document_fingerprint: str | None = None

    @property
    def is_pdf(self) -> bool:
        return self.document_fingerprint is not None


def lesson_fingerprint(content: LessonContent) -> str:
    """First 16 hex characters of a SHA-256 hash of the lesson content."""
    return hashlib.sha256(content.model_dump_json().encode("utf-8")).hexdigest()[:16]


def thread_key(course_id, content: LessonContent, document_fingerprint=None) -> ChatThreadKey:
    return ChatThreadKey(
        course_id=str(course_id),
        lesson_number=content.lesson_number,
        lesson_fingerprint=lesson_fingerprint(content),
        document_fingerprint=document_fingerprint,
    )


def get_history(chats: dict, key: ChatThreadKey) -> list[ChatMessage]:
    """A copy of the thread, oldest first."""
    return list(chats.get(key, []))


def append_exchange(chats: dict, key: ChatThreadKey, question: ChatMessage, answer: ChatMessage) -> None:
    """Add a user question and its assistant answer together, nothing else."""
    if not isinstance(question, ChatMessage) or question.role != "user":
        raise ValueError("question must be a user ChatMessage")
    if not isinstance(answer, ChatMessage) or answer.role != "assistant":
        raise ValueError("answer must be an assistant ChatMessage")
    chats[key] = list(chats.get(key, [])) + [question, answer]


def clear_thread(chats: dict, key: ChatThreadKey) -> None:
    chats.pop(key, None)


def valid_thread_keys(course_id, lessons: dict, document_fingerprint) -> set:
    """The keys still valid for the current course, lessons and loaded PDF."""
    keys = set()
    if course_id is None:
        return keys
    for content in lessons.values():
        keys.add(thread_key(course_id, content))
        if document_fingerprint is not None:
            keys.add(thread_key(course_id, content, document_fingerprint))
    return keys


def prune_chats(chats: dict, valid_keys) -> list:
    """Delete every thread whose key is not valid any more. Returns the removed keys."""
    removed = [key for key in chats if key not in valid_keys]
    for key in removed:
        del chats[key]
    return removed

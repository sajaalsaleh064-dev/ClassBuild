"""Turn a course into one Markdown document (Step 11).

Pure Python: no Groq and no Streamlit, so it is tested as a plain function.
JSON files are for restoring the app; this Markdown file is for reading and
sharing.
"""

from __future__ import annotations

import re
import unicodedata

OPTION_LETTERS = "ABCD"
DEFAULT_FILENAME = "course.md"
MAX_FILENAME_STEM = 60


def _one_line(text) -> str:
    """Collapse text to one line, for list items and headings."""
    return " ".join(str(text).split())


def _sources_line(lesson, source_ids) -> str:
    """A section's citation line, e.g. 'Sources: p1-c1 (page 1), p2-c1 (page 2)'."""
    if not source_ids or lesson.grounding is None:
        return ""
    pages = {source.chunk_id: source.page_number for source in lesson.grounding.sources}
    parts = [f"{sid} (page {pages.get(sid, '?')})" for sid in source_ids]
    return "*Sources: " + ", ".join(parts) + "*"


def course_filename(title) -> str:
    """A safe download name from the title, e.g. introduction-to-python.md."""
    text = unicodedata.normalize("NFKD", str(title or ""))
    text = text.encode("ascii", "ignore").decode("ascii").lower()
    stem = re.sub(r"[^a-z0-9]+", "-", text).strip("-")[:MAX_FILENAME_STEM].strip("-")
    return f"{stem}.md" if stem else DEFAULT_FILENAME


def _lesson_markdown(lesson) -> list[str]:
    lines = []
    if lesson.is_grounded:
        pages = ", ".join(str(p) for p in lesson.cited_pages)
        lines += [f"*Based on {_one_line(lesson.grounding.source_filename)} · cited page(s): {pages}*", ""]
    lines += [lesson.introduction.strip(), ""]
    for section in lesson.sections:
        lines += [f"#### {_one_line(section.heading)}", "", section.explanation.strip(), ""]
        lines += ["**Example**", "", "```", section.example.rstrip(), "```", ""]
        sources = _sources_line(lesson, section.source_ids)
        if sources:
            lines += [sources, ""]
    lines += ["#### Summary", "", lesson.summary.strip(), "", "#### Exercises", ""]
    for i, exercise in enumerate(lesson.exercises, start=1):
        lines.append(f"{i}. {_one_line(exercise.question)} *(Hint: {_one_line(exercise.hint)})*")
    lines.append("")
    if lesson.is_grounded:
        lines += ["#### Sources", ""]
        for source in lesson.grounding.sources:
            lines.append(
                f"- {source.chunk_id} · {_one_line(source.source_filename)} · page {source.page_number}"
            )
        lines.append("")
    return lines


def _quiz_markdown(quiz) -> list[str]:
    lines = ["#### Quiz", ""]
    for i, question in enumerate(quiz.questions, start=1):
        lines.append(f"{i}. {_one_line(question.question)}")
        for letter, option in zip(OPTION_LETTERS, question.options):
            lines.append(f"   - {letter}. {_one_line(option)}")
    lines.append("")
    return lines


def course_to_markdown(outline, topic=None, lessons=None, quizzes=None) -> str:
    """The whole course as Markdown.

    lessons / quizzes: dictionaries keyed by lesson number. Lessons that were not
    generated yet are noted instead of skipped. Quizzes are shown without their
    answers; the Answer Key appears at the end only if there is at least one quiz.
    """
    lessons = lessons or {}
    quizzes = quizzes or {}
    lines = [f"# {_one_line(outline.title)}", ""]
    meta = [f"**Difficulty:** {outline.difficulty}", f"**Lessons:** {len(outline.lessons)}"]
    if topic:
        meta.insert(0, f"**Topic:** {_one_line(topic)}")
    lines += [" · ".join(meta), "", outline.description.strip(), ""]

    lines += ["## Course objectives", ""]
    lines += [f"- {_one_line(o)}" for o in outline.learning_objectives]
    lines += ["", "## Lesson outline", ""]
    for lesson in outline.lessons:
        lines.append(f"{lesson.lesson_number}. **{_one_line(lesson.title)}** — {_one_line(lesson.description)}")
    lines.append("")

    for lesson in outline.lessons:
        number = lesson.lesson_number
        lines += [f"## Lesson {number}: {_one_line(lesson.title)}", ""]
        lines += [f"- {_one_line(o)}" for o in lesson.learning_objectives]
        lines.append("")
        content = lessons.get(number)
        if content is None:
            lines += ["*This lesson has not been generated yet.*", ""]
            continue
        lines += _lesson_markdown(content)
        quiz = quizzes.get(number)
        if quiz is not None:
            lines += _quiz_markdown(quiz)

    quiz_numbers = [n for n in sorted(quizzes) if n in lessons]
    if quiz_numbers:
        lines += ["---", "", "## Answer Key", ""]
        for number in quiz_numbers:
            quiz = quizzes[number]
            lines += [f"### Lesson {number}: {_one_line(quiz.lesson_title)}", ""]
            for i, question in enumerate(quiz.questions, start=1):
                letter = OPTION_LETTERS[question.correct_answer]
                lines.append(
                    f"{i}. **{letter}** — {_one_line(question.options[question.correct_answer])}. "
                    f"{_one_line(question.explanation)}"
                )
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"

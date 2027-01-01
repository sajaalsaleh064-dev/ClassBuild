"""Mini ClassBuild - the Streamlit screen and the program's entry point.

Run with:  streamlit run app.py

Streamlit reruns this whole file on every click, so Groq is only called inside
`if` blocks that check a button was pressed. Everything the user generates is
kept in st.session_state.

Stage 2 adds an optional PDF: upload and chunking, local semantic search,
PDF-grounded lessons with page citations, and a tutor chat under every lesson.
Text taken from the PDF is untrusted, so it is shown with st.text / st.code,
never as Markdown or HTML.

Stage 3 keeps the previous course when a new request fails, saves and loads
courses as local JSON files (Saved Courses panel) and exports a course as
Markdown. A loaded PDF-based course keeps its citations, but PDF features stay
off until the PDF with the same fingerprint is uploaded again.
"""

from __future__ import annotations

import logging
import re
import uuid

import streamlit as st
from pydantic import ValidationError

from classbuild.course_config import (
    DEFAULT_DIFFICULTY,
    DEFAULT_LESSONS,
    DIFFICULTY_LEVELS,
    MAX_LESSONS,
    MIN_LESSONS,
    CourseConfigError,
    validate_course_config,
)
from classbuild.llm import (
    AuthenticationError,
    GroqClientError,
    GroqConnectionError,
    GroqServerError,
    GroqTimeoutError,
    MissingAPIKeyError,
    ModelNotFoundError,
    RateLimitError,
    redact_secrets,
)
from classbuild.export import course_filename, course_to_markdown
from classbuild.models import ChatMessage, CourseOutline, LessonContent, Quiz
from classbuild.persistence import (
    CourseStorageError,
    CourseStore,
    SavedCourse,
    SourceDocument,
    build_saved_course,
    new_course_id,
)
from classbuild.rag import (
    COURSE_MATERIAL_KEY,
    DOC_KEY,
    MAX_FILE_SIZE_MB,
    EmbeddingError,
    EmbeddingService,
    EmptyQueryError,
    ProcessedDocument,
    RetrievalError,
    attach_material_to_course,
    current_results,
    get_or_build_index,
    material_for_course,
    run_search,
    sync_learning_material,
)
from classbuild.services import (
    ChatInputError,
    ContentValidationError,
    CourseGenerationError,
    CourseGenerator,
    GroundedLessonGenerator,
    InsufficientEvidenceError,
    LessonChatContext,
    LessonChatService,
    LessonGenerator,
    QuizGenerator,
    QuizResult,
    QuizSubmissionError,
    append_exchange,
    clear_thread,
    get_history,
    grade_quiz,
    prune_chats,
    readable_citations,
    remove_stale_grounded_lessons,
    thread_key,
    valid_thread_keys,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("classbuild.app")

# --------------------------------------------------------------------------- #
# Session-state keys
# --------------------------------------------------------------------------- #
CONFIG_KEY = "course_config"
OUTLINE_KEY = "course_outline"
LESSONS_KEY = "lesson_contents"
COURSE_ID_KEY = "course_id"
QUIZZES_KEY = "quizzes"
RESULTS_KEY = "quiz_results"
ATTEMPTS_KEY = "quiz_attempts"
EVIDENCE_NOTICES_KEY = "evidence_notices"  # ADDED (Stage 2)
CHATS_KEY = "lesson_chats"  # ADDED (Stage 2)
UPLOADER_KEY = "pdf_uploader"  # ADDED (Stage 2)
# ADDED (Step 11): saving and loading
SAVED_ID_KEY = "saved_course_id"  # storage id (32 hex), set by the first save or a load
SAVED_CREATED_KEY = "saved_created_at"
SAVED_AT_KEY = "saved_updated_at"
SAVED_HASH_KEY = "saved_content_hash"  # content_hash() at the last save / load
SOURCE_DOC_KEY = "required_source_document"  # SourceDocument of a loaded PDF-based course
SELECTED_LESSON_KEY = "selected_lesson"
SAVE_FLASH_KEY = "save_flash"  # one message shown after a save or load rerun
SAVED_SELECT_KEY = "saved_course_choice"

COURSE_STATE_KEYS = (
    CONFIG_KEY,
    OUTLINE_KEY,
    LESSONS_KEY,
    COURSE_ID_KEY,
    QUIZZES_KEY,
    RESULTS_KEY,
    ATTEMPTS_KEY,
    COURSE_MATERIAL_KEY,
    EVIDENCE_NOTICES_KEY,
    CHATS_KEY,
    SAVED_ID_KEY,
    SAVED_CREATED_KEY,
    SAVED_AT_KEY,
    SAVED_HASH_KEY,
    SOURCE_DOC_KEY,
    SELECTED_LESSON_KEY,
)


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def _error_message(exc: Exception, what: str) -> str:
    """A clear, user-facing message for every kind of error."""
    if isinstance(exc, MissingAPIKeyError):
        return "The Groq API key is missing. Copy .env.example to .env and add your GROQ_API_KEY."
    if isinstance(exc, AuthenticationError):
        return "Groq rejected the API key. Check GROQ_API_KEY in your .env file."
    if isinstance(exc, ModelNotFoundError):
        return "The Groq model was not found. Check GROQ_MODEL in your .env file."
    if isinstance(exc, RateLimitError):
        return "Groq rate limit reached. Please wait a minute and try again."
    if isinstance(exc, GroqTimeoutError):
        return "Groq took too long to answer. Please try again."
    if isinstance(exc, GroqConnectionError):
        return "Could not reach Groq. Check your internet connection."
    if isinstance(exc, GroqServerError):
        return "Groq is having server problems. Please try again later."
    if isinstance(exc, EmbeddingError):
        return redact_secrets(f"PDF search is unavailable: {exc}")
    if isinstance(exc, (GroqClientError, CourseGenerationError, RetrievalError)):
        return redact_secrets(str(exc))  # CHANGED (Step 10): never show an API key
    return f"Something went wrong while generating the {what}. Please try again."


def _show_error(exc: Exception, what: str) -> None:
    st.error(_error_message(exc, what))
    problems = getattr(exc, "problems", None)
    if isinstance(exc, ContentValidationError) and problems:
        st.caption(redact_secrets("Details: " + "; ".join(problems)))


def _state_dict(key: str) -> dict:
    """Return a dictionary stored in session state, creating it first."""
    if key not in st.session_state or not isinstance(st.session_state[key], dict):
        st.session_state[key] = {}
    return st.session_state[key]


def get_lesson_cache() -> dict:
    """lesson number -> LessonContent."""
    return _state_dict(LESSONS_KEY)


def _course_id() -> str:
    return st.session_state.get(COURSE_ID_KEY, "course")


def current_pdf_fingerprint() -> str | None:
    """Fingerprint of the loaded PDF, or None."""
    document = st.session_state.get(DOC_KEY)
    return document.fingerprint if document is not None else None


def _pdf_key_part() -> str:
    fingerprint = current_pdf_fingerprint()
    return fingerprint[:12] if fingerprint else "nopdf"


_MARKDOWN_SPECIAL = re.compile(r"([\\`*_\[\]<>#|~$])")


def plain(text) -> str:
    """ADDED (Step 11): escape Markdown so a PDF file name is shown as plain text."""
    return _MARKDOWN_SPECIAL.sub(r"\\\1", str(text))


def required_source_document() -> SourceDocument | None:
    """ADDED (Step 11): for a loaded PDF-based course, the PDF its lessons came from."""
    return st.session_state.get(SOURCE_DOC_KEY)


def pdf_features_allowed() -> bool:
    """ADDED (Step 11): a PDF is loaded and, for a loaded PDF-based course, it is the same PDF."""
    document = st.session_state.get(DOC_KEY)
    if document is None:
        return False
    required = required_source_document()
    return required is None or document.fingerprint == required.fingerprint


# --------------------------------------------------------------------------- #
# Header and sidebar
# --------------------------------------------------------------------------- #
def render_header() -> None:
    st.title("🎓 Mini ClassBuild")
    st.subheader("Your AI course generator")
    st.write(
        "Enter a topic, choose a difficulty and the number of lessons. "
        "Mini ClassBuild creates a course outline, writes each lesson on demand, "
        "builds a five-question quiz for every lesson and lets you ask a tutor about it. "
        "Optionally upload a PDF to search it and ground lessons in its pages."
    )


def render_sidebar() -> None:
    with st.sidebar:
        st.header("About")
        st.write("Mini ClassBuild turns any topic into a short course using AI (Groq).")
        st.subheader("Available now")
        st.markdown(
            "- Course outline (2–5 lessons)\n"
            "- Full lesson content, one lesson at a time\n"
            "- Five-question quizzes with automatic grading\n"
            "- PDF upload, chunking and local semantic search\n"
            "- PDF-grounded lessons with page citations\n"
            "- A tutor chat under every lesson"
        )
        st.markdown(
            "- Saving, loading and Markdown export of courses\n"
            "- Offline evaluation and a final project check"
        )
        st.subheader("Current step")
        st.info("Stage 3 (Steps 10–12): reliability, saving and final checks")


# --------------------------------------------------------------------------- #
# Learning material (PDF)
# --------------------------------------------------------------------------- #
def render_learning_materials() -> None:
    st.subheader("📄 Learning material (optional)")
    uploaded = st.file_uploader(
        f"Upload a PDF (max {MAX_FILE_SIZE_MB} MB)",
        type=["pdf"],
        key=UPLOADER_KEY,
        help="Text is extracted and searched on your computer. Scanned PDFs (images only) are not supported.",
    )
    upload = (uploaded.name, uploaded.getvalue()) if uploaded is not None else None
    status = sync_learning_material(st.session_state, upload)

    if status.error:
        st.error(status.error)
        return
    if status.document is None:
        return
    if status.processed_now:
        document = status.document
        st.success(
            f"Extracted text from {document.pages_with_text} of {document.page_count} "
            f"page(s) and created {document.chunk_count} passages."
        )
    render_document_summary(status.document)
    render_pdf_search(status.document)


def render_document_summary(document: ProcessedDocument) -> None:
    st.caption(f"Loaded: {plain(document.source_filename)}")
    col1, col2, col3 = st.columns(3)
    col1.metric("Pages", document.page_count)
    col2.metric("Words", document.word_count)
    col3.metric("Chunks", document.chunk_count)
    if document.empty_pages:
        st.warning(
            "No text could be extracted from page(s): "
            + ", ".join(str(n) for n in document.empty_pages)
            + " (they may be images)."
        )
    with st.expander("Chunk preview"):
        for chunk in document.chunks[:5]:
            st.caption(f"{chunk.chunk_id} · page {chunk.page_number} · {chunk.char_count} characters")
            st.text(chunk.text)


def render_pdf_search(document: ProcessedDocument) -> None:
    with st.form(f"pdf_search_{document.fingerprint[:12]}"):
        query = st.text_input("Search the PDF by meaning", placeholder="e.g. What is the difference between lists and tuples?")
        submitted = st.form_submit_button("Search PDF")

    if submitted:
        try:
            with st.spinner("Searching the PDF..."):
                run_search(st.session_state, query, EmbeddingService())
        except EmptyQueryError as exc:
            st.warning(str(exc))
        except (RetrievalError, EmbeddingError) as exc:
            st.error(_error_message(exc, "search"))
        except Exception:
            logger.exception("Unexpected error during PDF search")
            st.error("Something went wrong while searching the PDF. Please try again.")

    outcome = current_results(st.session_state)
    if outcome is not None:
        render_search_results(outcome.query, outcome.results)


def render_search_results(query: str, results) -> None:
    st.markdown("**Top results**")
    st.caption(
        "Scores measure similarity of meaning (1 = very similar). A high score is not proof "
        "that a passage answers the question."
    )
    st.text(f"Query: {query}")
    for result in results:
        st.caption(
            f"#{result.rank} · {result.chunk_id} · page {result.page_number} · "
            f"similarity {result.score:.2f}"
        )
        st.text(result.text)


def render_course_material_note() -> None:
    document = st.session_state.get(DOC_KEY)
    if document is None:
        return
    if material_for_course(st.session_state) is not None:
        st.caption(f"📄 This course was generated while {plain(document.source_filename)} was loaded.")
    elif required_source_document() is None:
        st.caption(
            f"📄 {plain(document.source_filename)} was loaded after this course was generated. "
            "You can still use it as a reference for new lessons."
        )


# --------------------------------------------------------------------------- #
# Course form and outline
# --------------------------------------------------------------------------- #
def render_form() -> None:
    with st.form("course_form"):
        topic = st.text_input("Course topic", placeholder="e.g. Python Basics")
        difficulty = st.radio(
            "Difficulty",
            DIFFICULTY_LEVELS,
            index=DIFFICULTY_LEVELS.index(DEFAULT_DIFFICULTY),
            horizontal=True,
        )
        lesson_count = st.slider(
            "Number of lessons",
            min_value=MIN_LESSONS,
            max_value=MAX_LESSONS,
            value=DEFAULT_LESSONS,
        )
        submitted = st.form_submit_button("Generate Course", type="primary")

    if not submitted:
        return

    try:
        config = validate_course_config(topic, difficulty, lesson_count)
    except CourseConfigError as exc:
        for error in exc.errors:
            st.error(error)
        keep_previous_course_notice()
        return

    try:
        with st.spinner("Generating your course outline..."):
            outline = CourseGenerator().generate_outline(config)
    except (GroqClientError, CourseGenerationError) as exc:
        logger.warning("Outline generation failed: %s", type(exc).__name__)
        _show_error(exc, "course outline")
        keep_previous_course_notice()
        return
    except Exception:  # last guard: never crash the screen
        logger.exception("Unexpected error while generating the outline")
        st.error(_error_message(Exception(), "course outline"))
        keep_previous_course_notice()
        return

    # CHANGED (Step 10): the old course is cleared only now, after the new
    # outline was generated and validated, so a failure never empties the screen.
    for key in COURSE_STATE_KEYS:
        st.session_state.pop(key, None)
    st.session_state[CONFIG_KEY] = config.to_dict()
    st.session_state[OUTLINE_KEY] = outline
    st.session_state[COURSE_ID_KEY] = uuid.uuid4().hex[:8]
    attach_material_to_course(st.session_state)


def keep_previous_course_notice() -> None:
    """ADDED (Step 10): say that the course still shown is the previous one."""
    outline = st.session_state.get(OUTLINE_KEY)
    if outline is not None:
        st.info(
            f"Your previous course \"{outline.title}\" is still shown below. "
            "Nothing was changed."
        )


def render_pdf_reference_option() -> ProcessedDocument | None:
    """Checkbox, off by default. Returns the document to ground new lessons in, or None."""
    document = st.session_state.get(DOC_KEY)
    required = required_source_document()
    if document is None:
        if required is not None:
            st.caption(
                f"📄 This saved course is based on {plain(required.filename)}. Upload that PDF "
                "again to generate new PDF-based lessons or ask the PDF."
            )
        return None
    if not pdf_features_allowed():
        st.warning(
            f"📄 This saved course is based on {plain(required.filename)}, but the uploaded PDF is "
            "a different file. Upload the original PDF to use PDF features for this course."
        )
        return None
    use_pdf = st.checkbox(
        "Use Uploaded PDF as Reference",
        value=False,
        key=f"use_pdf_{_course_id()}_{document.fingerprint[:12]}",
        help="New lessons are based on passages from the PDF and show page citations.",
    )
    return document if use_pdf else None


def drop_stale_grounded_lessons() -> None:
    """Remove grounded lessons (and their quiz data) whose PDF is no longer loaded.

    CHANGED (Step 11): does nothing for a loaded course, whose grounded lessons
    are saved content.
    """
    if required_source_document() is not None:
        return
    removed = remove_stale_grounded_lessons(
        get_lesson_cache(),
        current_pdf_fingerprint(),
        _state_dict(QUIZZES_KEY),
        _state_dict(RESULTS_KEY),
        _state_dict(ATTEMPTS_KEY),
    )
    if removed:
        st.warning(
            "PDF-grounded lesson(s) "
            + ", ".join(str(n) for n in removed)
            + " were removed because their PDF is no longer loaded. You can generate them again."
        )


def prune_stale_chats() -> None:
    """Remove chat threads that no longer match the course, lesson version or PDF."""
    valid = valid_thread_keys(
        st.session_state.get(COURSE_ID_KEY), get_lesson_cache(), current_pdf_fingerprint()
    )
    prune_chats(_state_dict(CHATS_KEY), valid)


def current_evidence_notice(lesson_number: int) -> str | None:
    """A lesson's "not enough evidence" notice, only if it refers to the loaded PDF."""
    notice = _state_dict(EVIDENCE_NOTICES_KEY).get(lesson_number)
    if notice and notice.get("fingerprint") == current_pdf_fingerprint():
        return notice.get("message")
    return None


def render_outline() -> None:
    outline: CourseOutline | None = st.session_state.get(OUTLINE_KEY)
    if outline is None:
        return

    drop_stale_grounded_lessons()
    prune_stale_chats()

    st.divider()
    st.header(outline.title)
    st.caption(f"Difficulty: {outline.difficulty} · {len(outline.lessons)} lessons")
    st.write(outline.description)
    st.markdown("**Course objectives**")
    st.markdown("\n".join(f"- {o}" for o in outline.learning_objectives))
    render_course_material_note()
    course_id = _course_id()
    lessons = get_lesson_cache()
    render_markdown_download(outline, lessons)
    document = render_pdf_reference_option()

    selected = st.session_state.get(SELECTED_LESSON_KEY)
    for lesson in outline.lessons:
        number = lesson.lesson_number
        with st.expander(f"Lesson {number}: {lesson.title}", expanded=number == selected):
            st.write(lesson.description)
            st.markdown("\n".join(f"- {o}" for o in lesson.learning_objectives))
            if number in lessons:
                content = lessons[number]
                render_lesson_content(content)
                render_quiz_section(number)
                render_lesson_chat(outline, number, content)
                continue

            notice = current_evidence_notice(number)
            if notice:
                st.warning(notice)
                if st.button("Generate Without PDF", key=f"lesson_nopdf_{course_id}_{number}"):
                    if generate_lesson_content(number):
                        st.rerun()
            if st.button("Generate Lesson Content", key=f"lesson_btn_{course_id}_{number}"):
                # A new "not enough evidence" notice also reruns, so it appears
                # right away together with its "Generate Without PDF" button.
                if generate_lesson_content(number, document) or (
                    document is not None and current_evidence_notice(number)
                ):
                    st.rerun()


def render_markdown_download(outline: CourseOutline, lessons: dict) -> None:
    """ADDED (Step 11): download the course as Markdown (no Groq call)."""
    config = st.session_state.get(CONFIG_KEY) or {}
    markdown = course_to_markdown(outline, config.get("topic"), lessons, _state_dict(QUIZZES_KEY))
    st.download_button(
        "Download Course as Markdown",
        data=markdown,
        file_name=course_filename(outline.title),
        mime="text/markdown",
        key=f"download_md_{_course_id()}",
    )


# --------------------------------------------------------------------------- #
# Lessons
# --------------------------------------------------------------------------- #
def generate_grounded_lesson(outline, lesson_number, document) -> LessonContent:
    """Build the search index once if needed, then generate with the cached index."""
    service = EmbeddingService()
    index, _ = get_or_build_index(st.session_state, document, service)
    return GroundedLessonGenerator(embedding_service=service).generate_lesson(
        outline, lesson_number, document, index
    )


def generate_lesson_content(lesson_number: int, document: ProcessedDocument | None = None) -> bool:
    lessons = get_lesson_cache()
    if lesson_number in lessons:
        return True  # already generated: no API call

    outline = st.session_state.get(OUTLINE_KEY)
    notices = _state_dict(EVIDENCE_NOTICES_KEY)
    try:
        if document is not None:
            with st.spinner(f"Writing lesson {lesson_number} from the PDF..."):
                content = generate_grounded_lesson(outline, lesson_number, document)
        else:
            with st.spinner(f"Writing lesson {lesson_number}..."):
                content = LessonGenerator().generate_lesson(outline, lesson_number)
    except InsufficientEvidenceError as exc:
        logger.info("Not enough PDF evidence for lesson %s: %s", lesson_number, exc.reason)
        notices[lesson_number] = {
            "fingerprint": document.fingerprint,
            "reason": exc.reason,
            "message": str(exc),
        }
        st.warning(str(exc))
        return False
    except (RetrievalError, EmbeddingError) as exc:
        st.error(_error_message(exc, "lesson"))
        return False
    except (GroqClientError, CourseGenerationError) as exc:
        logger.warning("Lesson generation failed: %s", type(exc).__name__)
        _show_error(exc, "lesson")
        return False
    except Exception:
        logger.exception("Unexpected error while generating a lesson")
        st.error(_error_message(Exception(), "lesson"))
        return False

    lessons[lesson_number] = content
    notices.pop(lesson_number, None)
    st.session_state[SELECTED_LESSON_KEY] = lesson_number
    return True


def render_lesson_content(content: LessonContent) -> None:
    st.subheader(f"Lesson {content.lesson_number}: {content.title}")
    pages = {}
    if content.is_grounded:
        pages = {s.chunk_id: s.page_number for s in content.grounding.sources}
        st.info(
            f"📄 Based on {plain(content.grounding.source_filename)} · cited page(s): "
            + ", ".join(str(p) for p in content.cited_pages)
        )
        if current_pdf_fingerprint() != content.grounding.document_fingerprint:
            st.caption(
                "The PDF of this lesson is not loaded: its citations are shown as saved history."
            )
    st.write(content.introduction)
    for section in content.sections:
        st.markdown(f"#### {section.heading}")
        st.write(section.explanation)
        st.markdown("**Example**")
        st.code(section.example, language=None)
        if section.source_ids:
            st.caption(
                "Sources: " + ", ".join(f"{sid} (p. {pages.get(sid, '?')})" for sid in section.source_ids)
            )
    st.markdown("#### Summary")
    st.write(content.summary)
    st.markdown("#### Exercises")
    for i, exercise in enumerate(content.exercises, start=1):
        st.markdown(f"**Exercise {i}.** {exercise.question}")
        st.caption(f"Hint: {exercise.hint}")
    if content.is_grounded:
        render_lesson_sources(content)


def render_lesson_sources(content: LessonContent) -> None:
    st.markdown("#### Sources")
    for source in content.grounding.sources:
        st.caption(
            f"{source.chunk_id} · {source.source_filename} · page {source.page_number} · "
            f"similarity {source.similarity:.2f}"
        )
    show = st.checkbox(
        "Show passage text",
        key=f"show_sources_{_course_id()}_{content.lesson_number}_{content.grounding.document_fingerprint[:12]}",
    )
    if show:
        for source in content.grounding.sources:
            st.caption(f"{source.chunk_id} (page {source.page_number})")
            st.text(source.text)


# --------------------------------------------------------------------------- #
# Quizzes
# --------------------------------------------------------------------------- #
def quiz_widget_prefix(lesson_number: int) -> str:
    attempt = _state_dict(ATTEMPTS_KEY).get(lesson_number, 0)
    return f"quiz_{_course_id()}_l{lesson_number}_a{attempt}"


def retake_quiz(lesson_number: int) -> None:
    """Callback for Try Again: runs before the page redraws."""
    _state_dict(RESULTS_KEY).pop(lesson_number, None)
    attempts = _state_dict(ATTEMPTS_KEY)
    attempts[lesson_number] = attempts.get(lesson_number, 0) + 1


def render_quiz_section(lesson_number: int) -> None:
    st.markdown("### Quiz")
    quizzes = _state_dict(QUIZZES_KEY)
    results = _state_dict(RESULTS_KEY)
    quiz = quizzes.get(lesson_number)

    if quiz is None:
        if st.button("Generate Quiz", key=f"quiz_btn_{_course_id()}_{lesson_number}"):
            if generate_quiz(lesson_number):
                st.rerun()
        return

    result = results.get(lesson_number)
    if result is None:
        render_quiz_form(quiz)
    else:
        render_quiz_result(result)


def generate_quiz(lesson_number: int) -> bool:
    quizzes = _state_dict(QUIZZES_KEY)
    if lesson_number in quizzes:
        return True  # already generated: no API call

    outline = st.session_state.get(OUTLINE_KEY)
    content = get_lesson_cache().get(lesson_number)
    try:
        with st.spinner("Creating the quiz..."):
            quiz = QuizGenerator().generate_quiz(outline, lesson_number, content)
    except (GroqClientError, CourseGenerationError) as exc:
        logger.warning("Quiz generation failed: %s", type(exc).__name__)
        _show_error(exc, "quiz")
        return False
    except Exception:
        logger.exception("Unexpected error while generating a quiz")
        st.error(_error_message(Exception(), "quiz"))
        return False

    quizzes[lesson_number] = quiz
    st.session_state[SELECTED_LESSON_KEY] = lesson_number
    return True


def render_quiz_form(quiz: Quiz) -> None:
    prefix = quiz_widget_prefix(quiz.lesson_number)
    with st.form(f"{prefix}_form"):
        answers = []
        for i, question in enumerate(quiz.questions):
            answer = st.radio(
                f"**{i + 1}. {question.question}**",
                options=list(range(len(question.options))),
                format_func=lambda idx, opts=question.options: opts[idx],
                index=None,
                key=f"{prefix}_q{i}",
            )
            answers.append(answer)
        submitted = st.form_submit_button("Submit Answers", type="primary")

    if not submitted:
        return

    try:
        result = grade_quiz(quiz, answers)
    except QuizSubmissionError as exc:
        st.warning(str(exc))
        return

    _state_dict(RESULTS_KEY)[quiz.lesson_number] = result
    st.rerun()


def render_quiz_result(result: QuizResult) -> None:
    score = (
        f"Score: {result.correct_count}/{result.total_questions} · "
        f"{result.percentage:.0f}%"
    )
    if result.percentage >= 80:
        st.success(score)
    elif result.percentage >= 50:
        st.info(score)
    else:
        st.warning(score)

    for qr in result.question_results:
        mark = "✓" if qr.is_correct else "✗"
        st.markdown(f"**{mark} {qr.number}. {qr.question}**")
        st.write(f"Your answer: {qr.selected_text}")
        if not qr.is_correct:
            st.write(f"Correct answer: {qr.correct_text}")
        st.caption(f"Explanation: {qr.explanation}")

    prefix = quiz_widget_prefix(result.lesson_number)
    st.button(
        "Try Again",
        key=f"{prefix}_retake",
        on_click=retake_quiz,
        args=(result.lesson_number,),
    )


# --------------------------------------------------------------------------- #
# Lesson chat (tutor)
# --------------------------------------------------------------------------- #
def _clear_chat(key) -> None:
    clear_thread(_state_dict(CHATS_KEY), key)


def render_lesson_chat(outline: CourseOutline, lesson_number: int, content: LessonContent) -> None:
    st.markdown("### 💬 Ask the tutor")
    course_id = _course_id()
    document = st.session_state.get(DOC_KEY)
    use_pdf = False
    if document is not None and pdf_features_allowed():  # CHANGED (Step 11)
        use_pdf = st.toggle(
            "Answer from the uploaded PDF",
            value=False,
            key=f"chat_pdf_{course_id}_{lesson_number}_{document.fingerprint[:12]}",
        )
    chat_document = document if use_pdf else None
    key = thread_key(course_id, content, chat_document.fingerprint if chat_document else None)
    chats = _state_dict(CHATS_KEY)
    history = get_history(chats, key)

    for message in history:
        render_chat_message(message)

    mode = f"pdf_{document.fingerprint[:12]}" if chat_document else "lesson"
    question = st.chat_input(
        "Ask a question about this lesson",
        key=f"chat_input_{course_id}_{lesson_number}_{mode}",
    )
    if question is not None:
        if answer_question(outline, lesson_number, content, question, history, key, chat_document):
            st.rerun()

    if history:
        st.button(
            "Clear Chat",
            key=f"clear_chat_{course_id}_{lesson_number}_{mode}",
            on_click=_clear_chat,
            args=(key,),
        )


def answer_question(outline, lesson_number, content, question, history, key, document) -> bool:
    """Ask the tutor; save the exchange only after a complete answer."""
    config = st.session_state.get(CONFIG_KEY) or {}
    try:
        ctx = LessonChatContext.from_course(outline, lesson_number, content, topic=config.get("topic"))
        index = None
        service = None
        if document is not None:
            service = EmbeddingService()
            with st.spinner("Searching the PDF..."):
                index, _ = get_or_build_index(st.session_state, document, service)
        with st.spinner("Thinking..."):
            reply = LessonChatService(embedding_service=service).answer(
                ctx, question, history, document=document, index=index
            )
    except ChatInputError as exc:
        st.warning(str(exc))
        return False
    except (RetrievalError, EmbeddingError) as exc:
        st.error(_error_message(exc, "answer"))
        return False
    except (GroqClientError, CourseGenerationError) as exc:
        logger.warning("Chat answer failed: %s", type(exc).__name__)
        _show_error(exc, "answer")
        return False
    except Exception:
        logger.exception("Unexpected error while answering a chat question")
        st.error(_error_message(Exception(), "answer"))
        return False

    append_exchange(_state_dict(CHATS_KEY), key, reply.question, reply.answer)
    st.session_state[SELECTED_LESSON_KEY] = lesson_number
    return True


def render_chat_message(message: ChatMessage) -> None:
    with st.chat_message(message.role):
        if message.role == "user":
            st.text(message.content)
        else:
            render_answer_body(message)


def render_answer_body(message: ChatMessage) -> None:
    if message.mode == "pdf" and message.status == "insufficient_evidence":
        st.info(message.content)
        return
    if message.mode == "pdf":
        st.markdown(readable_citations(message.content, message.sources))
        st.caption(
            "Sources: "
            + "; ".join(
                f"page {s.page_number} ({s.chunk_id}, {plain(s.source_filename)})" for s in message.sources
            )
        )
    else:
        st.markdown(message.content)
    if message.truncated:
        st.caption("(This answer was cut off because it reached the length limit.)")


# --------------------------------------------------------------------------- #
# Saved courses (ADDED in Step 11)
# --------------------------------------------------------------------------- #
def current_saved_course(course_id: str) -> SavedCourse:
    """A validated SavedCourse built from session state (raises ValidationError)."""
    config = st.session_state.get(CONFIG_KEY) or {}
    outline = st.session_state[OUTLINE_KEY]
    return build_saved_course(
        course_id=course_id,
        topic=config.get("topic") or outline.title,
        outline=outline,
        lessons=get_lesson_cache(),
        quizzes=_state_dict(QUIZZES_KEY),
        created_at=st.session_state.get(SAVED_CREATED_KEY),
        selected_lesson=st.session_state.get(SELECTED_LESSON_KEY),
    )


def has_unsaved_changes() -> bool:
    saved_id = st.session_state.get(SAVED_ID_KEY)
    if saved_id is None or st.session_state.get(OUTLINE_KEY) is None:
        return st.session_state.get(OUTLINE_KEY) is not None
    try:
        return current_saved_course(saved_id).content_hash() != st.session_state.get(SAVED_HASH_KEY)
    except ValidationError:
        return True


def save_current_course(store: CourseStore) -> bool:
    """Save or update. Each failure has its own message and leaves state unchanged."""
    course_id = st.session_state.get(SAVED_ID_KEY) or new_course_id()
    try:
        course = current_saved_course(course_id)
        store.save(course)
    except ValidationError:
        logger.warning("Current course failed saved-course validation")
        st.error("This course could not be saved because its content is not consistent. Please try again.")
        return False
    except CourseStorageError as exc:
        st.error(str(exc))
        return False
    except OSError as exc:
        logger.warning("Saving failed: %s", type(exc).__name__)
        st.error("The course could not be written to the save folder. Check that the folder is writable.")
        return False

    updating = SAVED_ID_KEY in st.session_state
    st.session_state[SAVED_ID_KEY] = course.course_id
    st.session_state[SAVED_CREATED_KEY] = course.created_at
    st.session_state[SAVED_AT_KEY] = course.updated_at
    st.session_state[SAVED_HASH_KEY] = course.content_hash()
    st.session_state[SAVE_FLASH_KEY] = "Saved course updated." if updating else "Course saved."
    return True


def restore_saved_course(course: SavedCourse) -> None:
    """Replace the course on screen with a saved one, without any Groq call.

    A new session course id means no old chat, quiz answer or widget state can
    match it.
    """
    old_id = st.session_state.get(COURSE_ID_KEY)
    for key in COURSE_STATE_KEYS:
        st.session_state.pop(key, None)
    if old_id:
        for key in list(st.session_state.keys()):
            if isinstance(key, str) and f"_{old_id}_" in key:
                del st.session_state[key]

    st.session_state[CONFIG_KEY] = {
        "topic": course.topic,
        "difficulty": course.difficulty,
        "lesson_count": len(course.outline.lessons),
    }
    st.session_state[OUTLINE_KEY] = course.outline
    st.session_state[LESSONS_KEY] = course.lessons_by_number()
    st.session_state[QUIZZES_KEY] = course.quizzes_by_number()
    st.session_state[COURSE_ID_KEY] = uuid.uuid4().hex[:8]
    st.session_state[SAVED_ID_KEY] = course.course_id
    st.session_state[SAVED_CREATED_KEY] = course.created_at
    st.session_state[SAVED_AT_KEY] = course.updated_at
    st.session_state[SAVED_HASH_KEY] = course.content_hash()
    st.session_state[SOURCE_DOC_KEY] = course.source_document
    st.session_state[COURSE_MATERIAL_KEY] = (
        course.source_document.fingerprint if course.source_document else None
    )
    if course.selected_lesson is not None:
        st.session_state[SELECTED_LESSON_KEY] = course.selected_lesson


def _summary_label(summary) -> str:
    when = summary.updated_at.astimezone().strftime("%Y-%m-%d %H:%M")
    parts = [
        summary.title,
        summary.difficulty,
        f"{summary.generated_lessons}/{summary.lesson_count} lessons",
        f"{summary.quiz_count} quiz(zes)",
    ]
    if summary.pdf_based:
        parts.append("PDF-based")
    parts.append(f"updated {when}")
    parts.append(f"id {summary.course_id[:6]}")
    return " · ".join(parts)


def render_saved_courses(store: CourseStore | None = None) -> None:
    store = store or CourseStore()
    st.subheader("💾 Saved courses")
    flash = st.session_state.pop(SAVE_FLASH_KEY, None)
    if flash:
        st.success(flash)

    if st.session_state.get(OUTLINE_KEY) is not None:
        saved_id = st.session_state.get(SAVED_ID_KEY)
        if saved_id is None:
            label = "Save Course"
        else:
            label = "Update Saved Course"
            if has_unsaved_changes():
                st.caption("You have unsaved changes.")
            else:
                st.caption("All changes are saved.")
        if st.button(label, key=f"save_course_{_course_id()}"):
            if save_current_course(store):
                st.rerun()

    try:
        listing = store.list_courses()
    except OSError:
        st.error("The save folder could not be read.")
        return
    for problem in listing.problems:
        st.warning(f"A saved file could not be read and was skipped: {problem}")
    if not listing.courses:
        st.caption("No saved courses yet.")
        return

    summaries = {summary.course_id: summary for summary in listing.courses}
    choice = st.selectbox(
        "Saved courses",
        options=list(summaries),
        format_func=lambda cid: _summary_label(summaries[cid]),
        key=SAVED_SELECT_KEY,
    )
    if st.button("Load Selected Course", key="load_saved_course") and choice:
        try:
            course = store.load(choice)
        except CourseStorageError as exc:
            st.error(str(exc))
            return
        except OSError:
            st.error("This saved course could not be read.")
            return
        restore_saved_course(course)
        st.session_state[SAVE_FLASH_KEY] = f"Loaded \"{course.title}\"."
        st.rerun()


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def main() -> None:
    st.set_page_config(page_title="Mini ClassBuild", page_icon="🎓", layout="centered")
    render_sidebar()
    render_header()
    # CHANGED (Step 11): the panel is filled after render_outline(), so it sees
    # lessons and quizzes generated in the same rerun.
    saved_panel = st.container()
    render_learning_materials()
    render_form()
    render_outline()
    with saved_panel:
        render_saved_courses()


if __name__ == "__main__":
    main()

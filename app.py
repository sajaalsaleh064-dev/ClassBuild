"""Mini ClassBuild - the Streamlit screen and the program's entry point.

Run with:  streamlit run app.py

Streamlit reruns this whole file on every click, so Groq is only called inside
`if` blocks that check a button was pressed. Everything the user generates is
kept in st.session_state.

Stage 2 adds an optional PDF: upload and chunking, local semantic search,
PDF-grounded lessons with page citations, and a tutor chat under every lesson.
Text taken from the PDF is untrusted, so it is shown with st.text / st.code,
never as Markdown or HTML.
"""

from __future__ import annotations

import logging
import uuid

import streamlit as st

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
)
from classbuild.models import ChatMessage, CourseOutline, LessonContent, Quiz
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
        return f"PDF search is unavailable: {exc}"
    if isinstance(exc, (GroqClientError, CourseGenerationError, RetrievalError)):
        return str(exc)
    return f"Something went wrong while generating the {what}. Please try again."


def _show_error(exc: Exception, what: str) -> None:
    st.error(_error_message(exc, what))
    problems = getattr(exc, "problems", None)
    if isinstance(exc, ContentValidationError) and problems:
        st.caption("Details: " + "; ".join(problems))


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
        st.subheader("Coming soon")
        st.markdown("- Saving and exporting courses\n- Progress tracking")
        st.subheader("Current step")
        st.info("Stage 2 (Steps 6–9): PDF, search, grounded lessons and tutor chat")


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
    st.caption(f"Loaded: {document.source_filename}")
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
        st.caption(f"📄 This course was generated while {document.source_filename} was loaded.")
    else:
        st.caption(
            f"📄 {document.source_filename} was loaded after this course was generated. "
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

    # A new request always starts from a clean slate.
    for key in COURSE_STATE_KEYS:
        st.session_state.pop(key, None)

    try:
        config = validate_course_config(topic, difficulty, lesson_count)
    except CourseConfigError as exc:
        for error in exc.errors:
            st.error(error)
        return

    try:
        with st.spinner("Generating your course outline..."):
            outline = CourseGenerator().generate_outline(config)
    except (GroqClientError, CourseGenerationError) as exc:
        logger.warning("Outline generation failed: %s", type(exc).__name__)
        _show_error(exc, "course outline")
        return
    except Exception:  # last guard: never crash the screen
        logger.exception("Unexpected error while generating the outline")
        st.error(_error_message(Exception(), "course outline"))
        return

    st.session_state[CONFIG_KEY] = config.to_dict()
    st.session_state[OUTLINE_KEY] = outline
    st.session_state[COURSE_ID_KEY] = uuid.uuid4().hex[:8]
    attach_material_to_course(st.session_state)


def render_pdf_reference_option() -> ProcessedDocument | None:
    """Checkbox, off by default. Returns the document to ground new lessons in, or None."""
    document = st.session_state.get(DOC_KEY)
    if document is None:
        return None
    use_pdf = st.checkbox(
        "Use Uploaded PDF as Reference",
        value=False,
        key=f"use_pdf_{_course_id()}_{document.fingerprint[:12]}",
        help="New lessons are based on passages from the PDF and show page citations.",
    )
    return document if use_pdf else None


def drop_stale_grounded_lessons() -> None:
    """Remove grounded lessons (and their quiz data) whose PDF is no longer loaded."""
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
    document = render_pdf_reference_option()

    course_id = _course_id()
    lessons = get_lesson_cache()
    for lesson in outline.lessons:
        number = lesson.lesson_number
        with st.expander(f"Lesson {number}: {lesson.title}", expanded=number in lessons):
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
    return True


def render_lesson_content(content: LessonContent) -> None:
    st.subheader(f"Lesson {content.lesson_number}: {content.title}")
    pages = {}
    if content.is_grounded:
        pages = {s.chunk_id: s.page_number for s in content.grounding.sources}
        st.info(
            f"📄 Based on {content.grounding.source_filename} · cited page(s): "
            + ", ".join(str(p) for p in content.cited_pages)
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
    if document is not None:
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
                f"page {s.page_number} ({s.chunk_id}, {s.source_filename})" for s in message.sources
            )
        )
    else:
        st.markdown(message.content)
    if message.truncated:
        st.caption("(This answer was cut off because it reached the length limit.)")


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def main() -> None:
    st.set_page_config(page_title="Mini ClassBuild", page_icon="🎓", layout="centered")
    render_sidebar()
    render_header()
    render_learning_materials()
    render_form()
    render_outline()


if __name__ == "__main__":
    main()

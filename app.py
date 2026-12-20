"""Mini ClassBuild - the Streamlit screen and the program's entry point.

Run with:  streamlit run app.py

Streamlit reruns this whole file on every click, so Groq is only called inside
`if` blocks that check a button was pressed. Everything the user generates is
kept in st.session_state.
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
from classbuild.models import CourseOutline, LessonContent, Quiz
from classbuild.services import (
    ContentValidationError,
    CourseGenerationError,
    CourseGenerator,
    LessonGenerator,
    QuizGenerator,
    QuizResult,
    QuizSubmissionError,
    grade_quiz,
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

COURSE_STATE_KEYS = (
    CONFIG_KEY,
    OUTLINE_KEY,
    LESSONS_KEY,
    COURSE_ID_KEY,
    QUIZZES_KEY,
    RESULTS_KEY,
    ATTEMPTS_KEY,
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
    if isinstance(exc, (GroqClientError, CourseGenerationError)):
        return str(exc)
    return f"Something went wrong while generating the {what}. Please try again."


def _show_error(exc: Exception, what: str) -> None:
    st.error(_error_message(exc, what))
    problems = getattr(exc, "problems", None)
    if isinstance(exc, ContentValidationError) and problems:
        with st.expander("Details"):
            for problem in problems:
                st.write(f"- {problem}")


def _state_dict(key: str) -> dict:
    """Return a dictionary stored in session state, creating it first."""
    if key not in st.session_state or not isinstance(st.session_state[key], dict):
        st.session_state[key] = {}
    return st.session_state[key]


def get_lesson_cache() -> dict:
    """lesson number -> LessonContent."""
    return _state_dict(LESSONS_KEY)


# --------------------------------------------------------------------------- #
# Header and sidebar
# --------------------------------------------------------------------------- #
def render_header() -> None:
    st.title("🎓 Mini ClassBuild")
    st.subheader("Your AI course generator")
    st.write(
        "Enter a topic, choose a difficulty and the number of lessons. "
        "Mini ClassBuild creates a course outline, writes each lesson on demand "
        "and builds a five-question quiz for every lesson that is graded instantly."
    )


def render_sidebar() -> None:
    with st.sidebar:
        st.header("About")
        st.write("Mini ClassBuild turns any topic into a short course using AI (Groq).")
        st.subheader("Available now")
        st.markdown(
            "- Course outline (2–5 lessons)\n"
            "- Full lesson content, one lesson at a time\n"
            "- Five-question quizzes with automatic grading"
        )
        st.subheader("Coming soon")
        st.markdown("- Saving and exporting courses\n- Progress tracking")
        st.subheader("Current step")
        st.info("Step 5: quizzes with local grading")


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


def render_outline() -> None:
    outline: CourseOutline | None = st.session_state.get(OUTLINE_KEY)
    if outline is None:
        return

    st.divider()
    st.header(outline.title)
    st.caption(f"Difficulty: {outline.difficulty} · {len(outline.lessons)} lessons")
    st.write(outline.description)
    st.markdown("**Course objectives**")
    st.markdown("\n".join(f"- {o}" for o in outline.learning_objectives))

    course_id = st.session_state.get(COURSE_ID_KEY, "course")
    lessons = get_lesson_cache()
    for lesson in outline.lessons:
        number = lesson.lesson_number
        with st.expander(f"Lesson {number}: {lesson.title}", expanded=number in lessons):
            st.write(lesson.description)
            st.markdown("\n".join(f"- {o}" for o in lesson.learning_objectives))
            if number in lessons:
                render_lesson_content(lessons[number])
                render_quiz_section(number)
            elif st.button("Generate Lesson Content", key=f"lesson_btn_{course_id}_{number}"):
                if generate_lesson_content(number):
                    st.rerun()


# --------------------------------------------------------------------------- #
# Lessons
# --------------------------------------------------------------------------- #
def generate_lesson_content(lesson_number: int) -> bool:
    lessons = get_lesson_cache()
    if lesson_number in lessons:
        return True  # already generated: no API call

    outline = st.session_state.get(OUTLINE_KEY)
    try:
        with st.spinner(f"Writing lesson {lesson_number}..."):
            content = LessonGenerator().generate_lesson(outline, lesson_number)
    except (GroqClientError, CourseGenerationError) as exc:
        logger.warning("Lesson generation failed: %s", type(exc).__name__)
        _show_error(exc, "lesson")
        return False
    except Exception:
        logger.exception("Unexpected error while generating a lesson")
        st.error(_error_message(Exception(), "lesson"))
        return False

    lessons[lesson_number] = content
    return True


def render_lesson_content(content: LessonContent) -> None:
    st.subheader(f"Lesson {content.lesson_number}: {content.title}")
    st.write(content.introduction)
    for section in content.sections:
        st.markdown(f"#### {section.heading}")
        st.write(section.explanation)
        st.markdown("**Example**")
        st.code(section.example, language=None)
    st.markdown("#### Summary")
    st.write(content.summary)
    st.markdown("#### Exercises")
    for i, exercise in enumerate(content.exercises, start=1):
        st.markdown(f"**Exercise {i}.** {exercise.question}")
        st.caption(f"Hint: {exercise.hint}")


# --------------------------------------------------------------------------- #
# Quizzes
# --------------------------------------------------------------------------- #
def quiz_widget_prefix(lesson_number: int) -> str:
    course_id = st.session_state.get(COURSE_ID_KEY, "course")
    attempt = _state_dict(ATTEMPTS_KEY).get(lesson_number, 0)
    return f"quiz_{course_id}_l{lesson_number}_a{attempt}"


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
        course_id = st.session_state.get(COURSE_ID_KEY, "course")
        if st.button("Generate Quiz", key=f"quiz_btn_{course_id}_{lesson_number}"):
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
# Entry point
# --------------------------------------------------------------------------- #
def main() -> None:
    st.set_page_config(page_title="Mini ClassBuild", page_icon="🎓", layout="centered")
    render_sidebar()
    render_header()
    render_form()
    render_outline()


if __name__ == "__main__":
    main()

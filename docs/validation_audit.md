# Validation audit (Step 10)

This audit lists every place where Mini ClassBuild accepts data it did not
create itself (the AI, a PDF, a saved file, the user), what is checked there,
and what happens when the check fails. Two gaps were found and closed in Step 10.

## 1. What is checked

| Input | Where | Checks | On failure |
|---|---|---|---|
| Course form | `course_config.validate_course_config` | topic 3–200 characters, known difficulty, 2–5 lessons | errors shown, no Groq request, previous course kept |
| Outline from the AI | `models/course.py` | strict schema, no extra fields, lesson count and numbers 1..N, difficulty matches the request, 2–5 objectives, **unique lesson titles** (new) | one JSON retry, then a clear error; previous course kept |
| Lesson from the AI | `models/lesson.py` | right lesson number and title, 2–5 sections, 2–4 exercises, no empty text | one JSON retry for broken JSON; wrong content is not retried |
| Grounded lesson | `grounded_lesson_generator.py` | only retrieved chunk ids, each section cites, sources copied from retrieval, fingerprint matches, **no uncited page mentions** (new) | one regeneration without citations, then a notice with "Generate Without PDF" |
| Quiz from the AI | `models/quiz.py` | 5 questions, 4 distinct options, answer index 0–3, no duplicate questions | one JSON retry, then a clear error |
| Quiz answers | `quiz_grader.grade_quiz` | every question answered, index in range | warning, nothing graded |
| PDF upload | `rag/pdf_processor.py` | extension and type, size limit, not empty, opens, has text | clear error, nothing stored |
| PDF answers in chat | `lesson_chat.py` | only retrieved ids, citation required, no uncited page mentions | "the PDF does not cover this" |
| Saved course file | `persistence/` | size ≤ 2 MB, valid JSON object, schema version, full model validation, id matches file name, lessons and quizzes consistent with the outline, PDF fingerprint consistent | file reported as damaged and skipped; the app keeps running |
| Course id | `CourseStore.path_for` | exactly 32 hex characters, resolved path stays in the save folder | refused (no path traversal) |
| Groq errors | `llm/groq_client.py` | message passed through `redact_secrets` | the key is replaced by `[redacted]` |

## 2. Gaps found and closed

1. **Duplicate lesson titles.** Two lessons called "Variables" and
   " variables " passed validation and then collided in the interface and in
   exported Markdown. Now `CourseOutline` compares titles case- and
   space-insensitively and rejects duplicates with
   "Lesson titles must be different".
2. **Uncited page mentions in grounded lessons.** The chat already refused an
   answer that named a page it did not cite, but a grounded lesson could still
   write "as page 7 explains" while citing only page 1. Now
   `uncited_page_mentions` checks every text field of a grounded lesson and the
   lesson is rejected with a clear message.

## 3. Retry budget

Two independent retry layers exist:

- **SDK retries** (`GROQ_MAX_RETRIES`, default 1, clamped 0–3): only for
  temporary problems — 408, 409, 429, 5xx, timeouts and connection errors.
  400, 401, 403 and 404 are never retried.
- **JSON retries** (`MAX_ATTEMPTS = 2`): only when the answer is not valid JSON
  or was cut off.

Worst case for one outline, lesson or quiz: `2 × (1 + 1) = 4` HTTP requests.
A grounded lesson may regenerate once when it has no citations, so its worst
case is `2 × 2 × 2 = 8`. Both budgets are proven in `tests/test_reliability.py`
by counting real HTTP attempts of the Groq SDK.

## 4. Secrets

- The API key is read from `.env` only and never stored in session state, a
  saved course, a log or the evaluation results.
- Every error message shown to the user passes through `redact_secrets`.
- `final_check.py` and the evaluation run with `GROQ_API_KEY=""` and the
  network blocked.

# Mini ClassBuild — Stage 3 note

## 1. One validation rule: lesson titles must be different

`CourseOutline` (`classbuild/models/course.py`) compares lesson titles after
removing extra spaces and ignoring case. "Lists", "lists" and "  LISTS " count
as the same title, and the outline is rejected with *"Lesson titles must be
different"*. Without this rule, two lessons could have the same title and be
confused in the interface and in the exported Markdown.

Proven by: `tests.test_reliability.AuditRuleTests.test_duplicate_lesson_title_rejected`
(evaluation scenario 3).

## 2. One reliability check: permanent errors are never retried

Temporary Groq failures (408, 409, 429, 5xx, timeouts, connection errors) are
retried `GROQ_MAX_RETRIES` times (default 1, allowed 0–3). Permanent errors
(400, 401, 403, 404) are not retried, because asking again cannot fix a wrong
key or model. The test uses the real Groq SDK with an in-memory HTTP server and
counts the requests: even with `max_retries=3`, a 401 produces exactly one
request.

Proven by: `tests.test_reliability.SdkRetryTests.test_client_errors_never_retried`
(evaluation scenario 18). The combined budget (JSON retry × SDK retry) is at
most 4 requests for an outline, lesson or quiz, and 8 for a grounded lesson
(scenario 19).

## 3. What is saved

`saved_courses/course-<id>.json` contains the topic, difficulty, outline,
generated lessons (with their PDF citations), quizzes, the selected lesson,
timestamps, a schema version, a random course id and, for a PDF-based course,
only the PDF's file name and SHA-256 fingerprint.

It never contains the API key, chat history, submitted quiz answers, the
original PDF or embedding vectors. Every file is validated when written and
again when read. A damaged file is reported and skipped.

## 4. Offline verification vs a live API test

- **Offline verification** (unit tests, `run_evaluation.py`, the end-to-end
  test, `final_check.py`) uses prepared answers and fake clients, with the
  network blocked and no API key. It proves that the code handles the defined
  cases correctly and repeatably. It does not prove that my Groq account,
  network or model work now, or that AI content is factually correct.
- **A live API test** (`scripts/test_groq_connection.py` and the live smoke
  test in Streamlit) uses my real key and the real model. It shows that the
  whole system works today, but its answers change every time, so it cannot
  replace repeatable tests.

## 5. Results of the submitted version

<!-- Fill in from your own run; do not type numbers you did not see. -->
- `python scripts/final_check.py --verbose`: ___/5 checks passed
- `python scripts/run_evaluation.py`: ___/25 scenarios passed
  (report: `evaluation_results/evaluation-<time>.json`)

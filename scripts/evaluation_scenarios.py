"""The offline evaluation scenarios (Step 10).

Each scenario names one behaviour a student or reviewer cares about and the
existing unit tests that prove it. run_evaluation.py runs exactly these tests
and reports every scenario as PASS or FAIL. No scenario calls Groq or the
network: they run on prepared answers and fake clients.
"""

from dataclasses import dataclass

T = "tests."


@dataclass(frozen=True)
class Scenario:
    number: int
    name: str
    category: str
    checks: str
    tests: tuple


SCENARIOS = (
    # ---------------------------------------------------------------- outlines
    Scenario(1, "Valid outline is accepted", "Outlines",
             "A well-formed outline with the requested lessons passes validation.",
             (T + "test_course_models.ValidOutlineTests.test_valid_outline_passes",
              T + "test_course_generator.SuccessfulGenerationTests.test_success_on_first_attempt")),
    Scenario(2, "Wrong lesson count, numbers or difficulty rejected", "Outlines",
             "The outline must match the request exactly.",
             (T + "test_course_models.RejectedOutlineTests.test_wrong_lesson_count",
              T + "test_course_models.RejectedOutlineTests.test_nonsequential_lesson_numbers",
              T + "test_course_models.RejectedOutlineTests.test_difficulty_must_match_request",
              T + "test_course_generator.ValidationTests.test_wrong_lesson_count_rejected_without_retry")),
    Scenario(3, "Duplicate lesson titles rejected", "Outlines",
             "Titles that differ only in case or spacing count as duplicates.",
             (T + "test_reliability.AuditRuleTests.test_duplicate_lesson_title_rejected",)),
    # ------------------------------------------------------- structured output
    Scenario(4, "Strict JSON schema request", "Structured output",
             "gpt-oss models get a strict json_schema; other models get json_object.",
             (T + "test_course_generator.GenerateJsonTests.test_strict_schema_mode_for_gpt_oss",
              T + "test_course_generator.GenerateJsonTests.test_json_object_mode_for_other_models",
              T + "test_course_generator.SchemaTests.test_schema_is_strict_mode_friendly")),
    Scenario(5, "Invalid or truncated JSON retried once", "Structured output",
             "One extra attempt, then a clear error.",
             (T + "test_course_generator.RetryTests.test_first_attempt_fails_second_succeeds",
              T + "test_course_generator.RetryTests.test_both_attempts_fail",
              T + "test_course_generator.RetryTests.test_truncated_output_is_retried",
              T + "test_reliability.RequestBudgetTests.test_invalid_json_retried_once")),
    Scenario(6, "Extra or missing fields rejected", "Structured output",
             "Pydantic models forbid unknown fields and require every field.",
             (T + "test_course_models.RejectedOutlineTests.test_extra_fields_rejected",
              T + "test_course_models.RejectedOutlineTests.test_missing_lesson_field",
              T + "test_lesson_generator.LessonModelTests.test_extra_fields_rejected")),
    # ----------------------------------------------------------------- lessons
    Scenario(7, "Lesson generated for the selected outline lesson", "Lessons",
             "Right number and title; wrong ones rejected.",
             (T + "test_lesson_generator.LessonGeneratorTests.test_generates_selected_lesson",
              T + "test_lesson_generator.LessonGeneratorTests.test_wrong_number_or_title_from_model_rejected")),
    Scenario(8, "Lessons generated once and cached", "Lessons",
             "Reruns never repeat a Groq request; a failure keeps old content.",
             (T + "test_app.AppTests.test_lessons_generated_individually_and_cached",
              T + "test_app.AppTests.test_failed_lesson_keeps_existing_content")),
    # ----------------------------------------------------------------- quizzes
    Scenario(9, "Quiz has five valid questions", "Quizzes",
             "Four distinct options, one correct answer index, right lesson.",
             (T + "test_quiz.QuizModelTests.test_valid_quiz_passes",
              T + "test_quiz.QuizModelTests.test_four_or_six_questions_rejected",
              T + "test_quiz.QuizModelTests.test_duplicate_options_rejected",
              T + "test_quiz.QuizModelTests.test_invalid_correct_answer_rejected")),
    Scenario(10, "Quiz graded locally", "Quizzes",
             "Scores are computed without Groq; incomplete answers rejected.",
             (T + "test_quiz.GradingTests.test_all_correct_is_100",
              T + "test_quiz.GradingTests.test_three_correct_is_60",
              T + "test_quiz.GradingTests.test_incomplete_submission_rejected",
              T + "test_app.QuizAppTests.test_submit_grades_locally_and_shows_feedback")),
    # ---------------------------------------------------------- RAG citations
    Scenario(11, "Retrieval finds the right page", "RAG citations",
             "Cosine ranking returns the relevant chunk with its page.",
             (T + "test_retrieval.RetrieverTests.test_dynamic_typing_found_on_page_1",
              T + "test_retrieval.RetrieverTests.test_top_k_ordering",
              T + "test_retrieval.RetrieverTests.test_unrelated_question_scores_low")),
    Scenario(12, "Grounded lessons cite only retrieved chunks", "RAG citations",
             "Invented or unretrieved ids rejected; sources come from retrieval.",
             (T + "test_grounded_lessons.GroundedLessonTests.test_valid_grounded_lesson",
              T + "test_grounded_lessons.GroundedLessonTests.test_invented_ids_rejected",
              T + "test_grounded_lessons.GroundedLessonTests.test_unretrieved_real_chunk_rejected",
              T + "test_grounded_lessons.GroundedLessonTests.test_sources_come_from_retrieval_not_the_model")),
    Scenario(13, "Weak evidence stops before Groq", "RAG citations",
             "Low similarity or no citations ends with a clear notice.",
             (T + "test_grounded_lessons.EvidenceGateTests.test_low_similarity_stops_before_groq",
              T + "test_grounded_lessons.EvidenceGateTests.test_no_citations_regenerates_once_then_fails",
              T + "test_app.GroundedLessonAppTests.test_low_evidence_offers_lesson_without_pdf")),
    Scenario(14, "No uncited page mentions", "RAG citations",
             "A grounded lesson or PDF answer may not name a page it did not cite.",
             (T + "test_reliability.AuditRuleTests.test_uncited_page_mention_rejected",
              T + "test_reliability.AuditRuleTests.test_cited_page_mention_accepted",
              T + "test_lesson_chat.PdfModeTests.test_uncited_page_mention_rejected")),
    # ----------------------------------------------------------------- chatbot
    Scenario(15, "Tutor chat uses the lesson and history", "Chatbot",
             "Follow-up questions receive the recent conversation.",
             (T + "test_lesson_chat.LessonModeTests.test_answer_uses_lesson_and_history",
              T + "test_lesson_chat.HistoryTests.test_only_recent_turns_sent",
              T + "test_app.LessonChatAppTests.test_lesson_mode_answer_and_history")),
    Scenario(16, "PDF answers are cited or refused", "Chatbot",
             "Answers need valid citations; otherwise the tutor says the PDF does not cover it.",
             (T + "test_lesson_chat.PdfModeTests.test_cited_answer",
              T + "test_lesson_chat.PdfModeTests.test_answer_without_citations_is_insufficient",
              T + "test_lesson_chat.PdfModeTests.test_unrelated_question_skips_groq",
              T + "test_app.LessonChatAppTests.test_pdf_mode_insufficient_evidence")),
    # ------------------------------------------------------ errors and retries
    Scenario(17, "Temporary errors retried within budget", "Errors and retries",
             "408/409/429/5xx, timeouts and connection errors retried GROQ_MAX_RETRIES times.",
             (T + "test_reliability.SdkRetryTests.test_temporary_errors_retried_once_by_default",
              T + "test_reliability.SdkRetryTests.test_retries_stop_within_budget",
              T + "test_reliability.SdkRetryTests.test_timeouts_give_a_clear_message",
              T + "test_reliability.RetrySettingTests.test_default_and_clamping")),
    Scenario(18, "Permanent errors never retried", "Errors and retries",
             "400/401/403/404 fail after one request with a clear message.",
             (T + "test_reliability.SdkRetryTests.test_client_errors_never_retried",
              T + "test_reliability.RequestBudgetTests.test_permanent_error_is_not_multiplied",
              T + "test_lesson_generator.LessonGeneratorTests.test_auth_and_rate_limit_not_retried")),
    Scenario(19, "Combined request budget is bounded", "Errors and retries",
             "JSON retries x SDK retries never exceed the documented worst case.",
             (T + "test_reliability.RequestBudgetTests.test_outline_worst_case_budget",
              T + "test_reliability.RequestBudgetTests.test_grounded_lesson_worst_case_budget")),
    Scenario(20, "API key never shown", "Errors and retries",
             "Error messages and the app redact gsk_ keys.",
             (T + "test_reliability.SecretRedactionTests.test_no_error_contains_the_key",
              T + "test_reliability.SecretRedactionTests.test_app_messages_are_redacted")),
    # ------------------------------------------------------------------- state
    Scenario(21, "Failed request keeps the previous course", "State",
             "A failed or invalid new request never empties the screen.",
             (T + "test_app.AppTests.test_failure_keeps_previous_course",
              T + "test_app.AppTests.test_invalid_topic_keeps_previous_course")),
    Scenario(22, "New course or PDF clears stale state", "State",
             "Lessons, quizzes, chats and grounded lessons of an old course or PDF are removed.",
             (T + "test_app.AppTests.test_new_course_clears_lessons",
              T + "test_app.QuizAppTests.test_new_course_clears_quiz_state",
              T + "test_app.LessonChatAppTests.test_new_course_clears_chats",
              T + "test_app.GroundedLessonAppTests.test_replacing_pdf_removes_grounded_lessons")),
    # -------------------------------------------------------- saving and loading
    Scenario(23, "Save and load round trip", "Saving and loading",
             "A saved course loads identically, with citations, and without Groq.",
             (T + "test_persistence.StoreRoundTripTests.test_save_and_load_identical",
              T + "test_persistence.StoreRoundTripTests.test_grounded_citations_survive",
              T + "test_app.SaveLoadAppTests.test_save_update_and_reopen_without_groq")),
    Scenario(24, "Saved files are safe", "Saving and loading",
             "No secrets, chats or vectors; damaged files, bad ids and oversized files handled.",
             (T + "test_persistence.SavedContentTests.test_nothing_secret_or_private_is_saved",
              T + "test_persistence.StoreSafetyTests.test_damaged_json",
              T + "test_persistence.StoreSafetyTests.test_path_traversal_and_bad_ids",
              T + "test_persistence.StoreSafetyTests.test_atomic_write_leaves_old_file",
              T + "test_app.SaveLoadAppTests.test_damaged_file_is_reported")),
    Scenario(25, "Markdown export is complete", "Saving and loading",
             "Lessons, sources, quizzes without answers, and an Answer Key at the end.",
             (T + "test_persistence.MarkdownExportTests.test_full_content_in_order",
              T + "test_persistence.MarkdownExportTests.test_quiz_without_answers_and_separate_key",
              T + "test_persistence.MarkdownExportTests.test_grounded_sources")),
)

CATEGORIES = tuple(dict.fromkeys(s.category for s in SCENARIOS))

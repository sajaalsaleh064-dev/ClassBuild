# How Mini ClassBuild works

A short tour of the code for a new reader. Each box is one module; the app
(`app.py`) only connects them and never contains AI or validation logic.

```
 form ──► course_config ──► CourseGenerator ──► CourseOutline (validated)
                                   │
          LessonGenerator ◄────────┤            PDF ──► pdf_processor ──► chunker
          QuizGenerator  ◄─────────┤                          │
          GroundedLessonGenerator ◄┴── retriever ◄── embeddings (local model)
          LessonChatService ◄──────────┘
                 │
   session state ├──► CourseStore (JSON in saved_courses/)
                 └──► markdown_export (download)
```

## 1. Asking the AI for structured data

`GroqClient.generate_json` sends a prompt with a strict JSON schema
(`structured_output.py`). The answer is parsed and validated by a Pydantic
model. Broken or truncated JSON is tried once more; content that is valid JSON
but wrong (for example a different lesson title) is rejected straight away,
because asking again rarely fixes it.

## 2. Outline, lessons and quizzes

- `CourseGenerator` creates the outline once per request.
- `LessonGenerator` writes one lesson when its button is pressed; the result
  is cached in session state, so reruns never call Groq again.
- `QuizGenerator` builds five questions from the full lesson text;
  `grade_quiz` scores the answers locally.

## 3. PDF grounding (RAG)

1. `pdf_processor` extracts and cleans the text page by page and computes a
   SHA-256 fingerprint of the file.
2. `chunker` cuts each page into overlapping chunks with ids such as `p3-c2`.
3. `embeddings` turns every chunk into a vector with the local
   all-MiniLM-L6-v2 model; this happens once per PDF.
4. `retriever` ranks chunks by cosine similarity to a question.
5. `GroundedLessonGenerator` only sends passages above a similarity threshold,
   lets the model cite their ids, and copies the sources from retrieval, never
   from the model.

## 4. Tutor chat

`LessonChatService` answers about the current lesson using the last few turns
of the conversation. In PDF mode the answer must cite retrieved chunks;
otherwise the tutor says the PDF does not cover the question.

## 5. Reliability (Step 10)

- Temporary Groq errors are retried by the SDK (`GROQ_MAX_RETRIES`).
- Error messages are redacted so an API key is never shown.
- A failed new request keeps the previous course on screen.

## 6. Saving, loading and export (Step 11)

- `build_saved_course` turns session state into a validated `SavedCourse`.
  It contains the outline, generated lessons, quizzes and, for PDF-based
  courses, the PDF's name and fingerprint — never the API key, chats, quiz
  answers, the PDF itself or vectors.
- `CourseStore` writes `course-<id>.json` atomically (temporary file, then
  rename) and validates everything again when loading.
- Loading a PDF-based course shows its citations as history. PDF features are
  unlocked only when a PDF with the same fingerprint is uploaded.
- `course_to_markdown` produces a readable document with the answer key at
  the end.

## 7. Checking the project (Step 12)

- `scripts/run_evaluation.py` runs 25 scenarios offline.
- `tests/test_end_to_end.py` runs the whole workflow once.
- `scripts/final_check.py` runs everything with one command.

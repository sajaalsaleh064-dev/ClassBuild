# Mini ClassBuild

An AI course generator built with **Python**, **Streamlit**, **Groq** (`openai/gpt-oss-20b`) and **Pydantic**.
This README is a step-by-step guide for a student who opens the project for the first time.

---

## 1. What the app does

Enter a topic, a difficulty and a number of lessons. Mini ClassBuild:

1. generates a **course outline** (2–5 lessons),
2. writes the **full content of each lesson** on demand,
3. builds a **five-question quiz** per lesson and **grades it locally**,
4. lets you **upload a PDF**, **search it by meaning** and generate **PDF-grounded lessons** with page citations,
5. gives every lesson a **tutor chat**, answering from the lesson or only from the PDF,
6. **saves and loads courses** as local JSON files and **exports** a course as Markdown.

Every AI answer is requested as structured JSON and must pass a Pydantic schema before it is shown.

## 2. The three stages

| Stage | Steps | Added |
|---|---|---|
| 1 | 1–5 | project setup, Groq connection, outline, lessons, quizzes |
| 2 | 6–9 | PDF upload and chunking, semantic search, grounded lessons, tutor chat |
| 3 | 10–12 | reliability and evaluation, saving/loading/export, end-to-end and final checks |

## 3. Requirements

- **Python 3.11 or newer** (tested with 3.11.9 on Windows).
- A free **Groq API key** from <https://console.groq.com/keys>.
- About 1 GB of disk space for PyTorch and the embedding model.
- An internet connection the first time the embedding model is downloaded.

## 4. Installation

```bash
git clone https://github.com/sajaalsaleh064-dev/ClassBuild.git
cd ClassBuild
```

Create and activate a virtual environment.

Windows (PowerShell):

```powershell
py -3.11 -m venv .venv311
.\.venv311\Scripts\Activate.ps1
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the libraries:

```bash
pip install -r requirements.txt
```

> **Windows Smart App Control:** very new releases of `regex` and `torch` can be
> blocked ("An Application Control policy has blocked this file").
> `requirements.txt` pins `regex<2026.12` and `torch<2.16`, which are known to work.

## 5. Configuration (`.env`)

Copy the template and add your key:

```powershell
copy .env.example .env
```

| Variable | Default | Meaning |
|---|---|---|
| `GROQ_API_KEY` | — (required) | your Groq key |
| `GROQ_MODEL` | `openai/gpt-oss-20b` | the Groq model |
| `GROQ_TIMEOUT_SECONDS` | `60` | seconds to wait for one answer |
| `GROQ_MAX_RETRIES` | `1` (allowed 0–3) | extra attempts for temporary errors |
| `MINICLASSBUILD_SAVE_DIR` | `saved_courses` | folder for saved courses |

**Never commit `.env`.** It is listed in `.gitignore`.

## 6. Running the app

Check the connection first:

```bash
python scripts/test_groq_connection.py
```

Then start the app:

```bash
streamlit run app.py
```

It opens at <http://localhost:8501>.

## 7. Using the app

1. Enter a topic, choose a difficulty and 2–5 lessons, then press **Generate Course**.
2. Open a lesson and press **Generate Lesson**.
3. Press **Generate Quiz**, answer all five questions and press **Submit Answers**. **Try Again** clears your answers.
4. Ask the tutor a question in the chat box under the lesson.
5. Use **Download Course as Markdown** to get a readable copy of the course.

If a new request fails, the previous course stays on screen with a notice.

## 8. Working with a PDF

1. Upload a text PDF (up to 10 MB) under **Learning material**.
2. Search it with **Search PDF**: results show the passage, the page and the similarity score.
3. Tick **Use Uploaded PDF as Reference** before generating a lesson to ground it in the PDF. Each section then lists its sources.
4. If the PDF does not cover a lesson, you get a notice and a **Generate Without PDF** button.
5. Switch the chat to **Answer from the uploaded PDF** to get answers only from the PDF, with page citations.

Uploading a different PDF removes the lessons and PDF chats based on the old one.

## 9. Saving, loading and exporting

- **Save Course** writes the course to `saved_courses/course-<id>.json`. After changes, the button becomes **Update Saved Course** and a note shows whether there are unsaved changes.
- **Load Selected Course** restores a saved course without any Groq request. Quiz answers and chats start fresh.
- A saved file contains the outline, generated lessons, quizzes and, for PDF-based courses, the PDF's name and fingerprint. It **never** contains the API key, chats, quiz answers, the PDF itself or embedding vectors.
- When you load a PDF-based course, its citations are shown as history. To generate new PDF lessons or ask the PDF, upload **the same PDF** again; a different file is refused.
- Damaged saved files are reported and skipped; the app keeps working.

## 10. Project structure

```
ClassBuild/
├── app.py                       Streamlit screen (entry point)
├── requirements.txt             libraries, one comment per line
├── .env.example                 template for .env
├── .streamlit/config.toml       upload limit (10 MB)
├── classbuild/
│   ├── config.py                settings from .env (timeout, retries)
│   ├── course_config.py         form values + validation
│   ├── llm/                     the only code that calls Groq (+ redact_secrets)
│   ├── models/                  Pydantic schemas: course, lesson, quiz, chat
│   ├── rag/                     PDF processing, chunking, embeddings, retrieval
│   ├── services/                generators, grading, grounded lessons, tutor chat
│   ├── persistence/             SavedCourse model and CourseStore (Stage 3)
│   └── export/                  Markdown export (Stage 3)
├── scripts/
│   ├── test_groq_connection.py  manual connection check
│   ├── evaluation_scenarios.py  the 25 offline scenarios
│   ├── run_evaluation.py        runs the evaluation
│   └── final_check.py           one command to check everything
├── docs/
│   ├── how_it_works.md          a tour of the code
│   └── validation_audit.md      what is validated, where and why
└── tests/                       automated tests (no API key needed)
```

## 11. How it works

The app is built in layers: `app.py` only draws the screen and keeps state;
`services/` contains the logic; `models/` validates every AI answer; `llm/` is
the only place that talks to Groq; `rag/` handles PDFs without any AI call.
See [docs/how_it_works.md](docs/how_it_works.md) for the full tour.

## 12. Reliability and validation

- Temporary Groq errors (408, 409, 429, 5xx, timeouts, connection errors) are retried `GROQ_MAX_RETRIES` times. 400/401/403/404 are never retried.
- Broken or truncated JSON is requested once more. The worst case is 4 requests for an outline, lesson or quiz, and 8 for a grounded lesson.
- Lesson titles must be unique. A grounded lesson may not mention a page it did not cite.
- Error messages never show an API key (`gsk_...` becomes `[redacted]`).

See [docs/validation_audit.md](docs/validation_audit.md).

## 13. Testing and evaluation

All tests run offline with fake clients and a fake embedding model. No API key is needed.

```bash
python -m unittest discover -s tests -t .
```

Offline evaluation (25 scenarios in 9 categories, network blocked):

```bash
python scripts/run_evaluation.py
```

Results are written to `evaluation_results/` (ignored by Git). Use `--no-json` to skip the files.

End-to-end test of the whole workflow:

```bash
python -m unittest tests.test_end_to_end
```

## 14. Final check before submission

```bash
python scripts/final_check.py --verbose
```

It checks the Python version, the installed libraries, the unit tests, the
evaluation and the end-to-end test, and prints `The project is ready to submit.`
only if all five pass. Before submitting, make sure you do **not** include
`.env`, API keys, virtual environments, `saved_courses/` or `evaluation_results/`.

## 15. Known limitations

- The free Groq tier has rate limits; if you hit one, wait a minute and try again.
- AI-generated content can still contain mistakes: the schemas check the structure, not the facts.
- Scanned PDFs (images only) have no extractable text; OCR is not supported.
- Tables, columns and formulas may lose their layout when the text is extracted.
- A high similarity score does not prove that a passage answers the question; citations show *where* an answer comes from, not that it is correct.
- The embedding model is English-oriented; other languages search less accurately.
- Saved courses are local files on one computer; there are no user accounts or sync.
- Chats and quiz answers are not saved.

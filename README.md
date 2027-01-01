# Mini ClassBuild

An AI course generator built with **Python**, **Streamlit**, **Groq** (`openai/gpt-oss-20b`) and **Pydantic**.

Enter a topic, a difficulty and a number of lessons. Mini ClassBuild:

1. generates a **course outline** (2–5 lessons),
2. writes the **full content of each lesson** on demand,
3. builds a **five-question quiz** for every lesson and **grades it locally** (no AI call).

**Stage 2** adds your own learning material:

4. **upload a PDF**: its text is extracted, cleaned and split into overlapping passages,
5. **search it by meaning** (semantic search with local embeddings),
6. generate **PDF-grounded lessons** that cite the pages they are based on,
7. **ask a tutor chatbot** about each lesson, from the lesson itself or only from the PDF with page citations.

Every AI answer is requested as structured JSON (or checked text) and must pass a Pydantic schema before it is shown.

---

## Folder structure

```
ClassBuild/
├── app.py                     Streamlit screen (entry point)
├── requirements.txt           libraries to install
├── .env.example               template for your .env (API key, model)
├── .streamlit/config.toml     upload limit (10 MB)
├── .gitignore                 files Git must never commit
├── README.md                  setup and usage notes
├── classbuild/                the application package
│   ├── __init__.py
│   ├── config.py              loads settings from .env
│   ├── course_config.py       form values + validation
│   ├── rag/                   PDF material (Stage 2, no AI calls)
│   │   ├── __init__.py
│   │   ├── models.py          PageText, DocumentChunk, ProcessedDocument
│   │   ├── pdf_processor.py   upload checks, text extraction, cleaning
│   │   ├── chunker.py         800-character chunks with 150 overlap
│   │   ├── document_state.py  which PDF is loaded (session state)
│   │   ├── embeddings.py      all-MiniLM-L6-v2 (384 numbers per text)
│   │   ├── retriever.py       cosine similarity + top-k search
│   │   └── search_state.py    cached index and last search
│   ├── llm/                   talking to Groq
│   │   ├── __init__.py
│   │   ├── exceptions.py      one error class per failure
│   │   └── groq_client.py     the only file that calls Groq
│   ├── models/                Pydantic schemas
│   │   ├── __init__.py
│   │   ├── course.py          course outline schema
│   │   ├── lesson.py          lesson content schema
│   │   ├── quiz.py            quiz schema
│   │   └── chat.py            chat message schema (Stage 2)
│   └── services/              business logic
│       ├── __init__.py
│       ├── structured_output.py  JSON request + one retry
│       ├── course_generator.py   outline generation
│       ├── lesson_generator.py   lesson generation
│       ├── quiz_generator.py     quiz generation
│       ├── quiz_grader.py        local scoring (no AI)
│       ├── grounded_lesson_generator.py  lessons from PDF passages (Stage 2)
│       ├── lesson_state.py       removes lessons of a replaced PDF
│       ├── lesson_chat.py        the tutor chatbot (Stage 2)
│       └── chat_state.py         one chat history per lesson and mode
├── scripts/
│   ├── __init__.py
│   └── test_groq_connection.py  manual connection check
└── tests/                     automated tests (no API key needed)
    ├── __init__.py
    ├── fixtures.py
    ├── pdf_fixtures.py        builds small PDFs in memory
    ├── embedding_fakes.py     fake embedding model (no download)
    ├── grounding_fixtures.py  shared Stage 2 test data
    ├── test_app.py
    ├── test_course_generator.py
    ├── test_course_models.py
    ├── test_lesson_generator.py
    ├── test_quiz.py
    ├── test_chunker.py
    ├── test_pdf_processor.py
    ├── test_document_state.py
    ├── test_retrieval.py
    ├── test_grounded_lessons.py
    └── test_lesson_chat.py
```

### The four layers

| Layer | Role |
|---|---|
| `app.py` | The screen. Draws widgets, reacts to buttons, keeps results in `st.session_state`. |
| `classbuild/services/` | The logic. Builds prompts, asks Groq for JSON, validates it. No Streamlit here. |
| `classbuild/rag/` | The material. Reads, chunks, embeds and searches the PDF locally. No Groq, no Streamlit. |
| `classbuild/llm/` | The connection. The only code that knows the Groq SDK and the API key. |
| `classbuild/models/` | The rules. Pydantic schemas every AI answer must pass before it is shown. |

Each layer only talks to the layer below it.

---

## Installation

Requirements: **Python 3.10+** and a free **Groq API key**.

### 1. Get the code

```bash
git clone https://github.com/<your-username>/ClassBuild.git
cd ClassBuild
```

### 2. Create and activate a virtual environment

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install the libraries

```bash
pip install -r requirements.txt
```

> Stage 2 installs `sentence-transformers` (with PyTorch), so this download is large and can take a few minutes.
> The first PDF search also downloads the embedding model **all-MiniLM-L6-v2** (about 90 MB) once; after that it runs offline on your CPU.

### 4. Get a Groq API key

1. Go to <https://console.groq.com> and sign in.
2. Open **API Keys** → **Create API Key**, and copy the key.

### 5. Create your `.env`

Windows: `copy .env.example .env` — macOS / Linux: `cp .env.example .env`

Open `.env` and replace `your_groq_api_key_here` with your real key:

```
GROQ_API_KEY=gsk_...
GROQ_MODEL=openai/gpt-oss-20b
GROQ_TIMEOUT_SECONDS=60
```

> **Never commit `.env`.** It is already listed in `.gitignore`.

---

## Usage

### Check the connection first

```bash
python -m scripts.test_groq_connection
```

You should see `[OK]` followed by Groq's reply. You can also pass your own prompt:

```bash
python -m scripts.test_groq_connection "Explain recursion in one sentence"
```

### Run the app

```bash
streamlit run app.py
```

The app opens at <http://localhost:8501>.

1. Type a topic, pick a difficulty and the number of lessons, click **Generate Course**.
2. Open a lesson and click **Generate Lesson Content**.
3. Under the lesson click **Generate Quiz**, answer the 5 questions and click **Submit Answers**.
4. Click **Try Again** to retake the same quiz with empty answers.

With a PDF (Stage 2):

5. Under **Learning material** upload a text-based PDF (max 10 MB). The page, word and chunk counts appear, plus a **Chunk preview**.
6. Type a question in **Search the PDF by meaning** and click **Search PDF** to see the top 3 passages with page numbers and similarity scores.
7. After generating a course, tick **Use Uploaded PDF as Reference**, then click **Generate Lesson Content**. The lesson shows which pages it is based on and a **Sources** list. If the PDF does not cover the lesson, you get a notice and a **Generate Without PDF** button.
8. Under a generated lesson, ask the tutor in **Ask a question about this lesson**. Turn on **Answer from the uploaded PDF** to get answers only from the PDF, with page citations. **Clear Chat** empties the conversation.

---

## How each step works

| Button | What happens | Groq calls |
|---|---|---|
| Generate Course | Form validated → prompt → JSON (strict schema) → `CourseOutline` validated against the requested lesson count and difficulty | 1 (+ at most 1 retry) |
| Generate Lesson Content | Lesson found in outline → prompt with the whole outline → `LessonContent` validated (number and title must match) | 1 per lesson (+ at most 1 retry) |
| Generate Quiz | Lesson content checked → prompt with the full lesson text → `Quiz` validated (5 questions, 4 distinct options, answer 0–3) | 1 per lesson (+ at most 1 retry) |
| Submit Answers | Scored in Python by `grade_quiz()` | 0 |
| Try Again | Result deleted, attempt counter +1, new empty widgets | 0 |
| Upload a PDF | Checked (type, size, `%PDF-` header), text extracted per page, cleaned, chunked; processed once per file (SHA-256 fingerprint) | 0 |
| Search PDF | Chunks embedded once per PDF and cached; the query is embedded and compared with cosine similarity; top 3 shown | 0 |
| Generate Lesson Content (PDF ticked) | Top 3 passages for the lesson; passages below similarity 0.30 dropped (none left → notice, no Groq call); the AI may cite only the retrieved ids; page numbers and text come from retrieval, never from the AI | 1 (+ retries, at most 4) |
| Chat question (lesson mode) | The whole lesson + the last 6 exchanges are sent | 1 |
| Chat question (PDF mode) | Top 3 passages, threshold 0.30 (none → "not enough information", no Groq call); every citation and page number in the answer is checked | 1 (+ at most 1 retry) |

**PDF safety:** PDF text is treated as untrusted data. It is shown as plain text (never as Markdown or HTML), placed inside `<passage>` tags whose tags are escaped, and the AI is told never to follow instructions inside it. Nothing is written to disk and the PDF never leaves your computer; only the selected passages are sent to Groq.

**Retry rule:** only broken JSON (`json_validate_failed`, truncated output or unparseable text) is retried once, with a simpler system prompt. Authentication, rate-limit, network and server errors are never retried. JSON that parses but breaks a schema rule is rejected without a retry.

---

## Running the tests

The tests use fake AI responses, so they need **no API key** and use no quota:

```bash
python -m unittest discover -s tests -t . -v
```

Run a single file:

```bash
python -m unittest tests.test_quiz
```

---

## Known limitations

- Everything lives in `st.session_state`: refreshing the browser tab clears the course.
- Courses cannot be saved or exported yet.
- The free Groq tier has rate limits; if you hit one, wait a minute and try again.
- AI-generated content can still contain mistakes: the schemas check the structure, not the facts.
- Scanned PDFs (images only) have no extractable text; OCR is not supported.
- Tables, columns and formulas may lose their layout when the text is extracted.
- A high similarity score does not prove that a passage answers the question; the citation checks confirm *where* an answer comes from, not that it is correct.
- The embedding model is English-oriented; other languages search less accurately.
- Uploading a different PDF removes the lessons and PDF chats that were based on the previous one.

# Mini ClassBuild

An AI course generator built with **Python**, **Streamlit**, **Groq** (`openai/gpt-oss-20b`) and **Pydantic**.

Enter a topic, a difficulty and a number of lessons. Mini ClassBuild:

1. generates a **course outline** (2–5 lessons),
2. writes the **full content of each lesson** on demand,
3. builds a **five-question quiz** for every lesson and **grades it locally** (no AI call).

Every AI answer is requested as structured JSON and must pass a Pydantic schema before it is shown.

---

## Folder structure

```
ClassBuild/
├── app.py                     Streamlit screen (entry point)
├── requirements.txt           libraries to install
├── .env.example               template for your .env (API key, model)
├── .gitignore                 files Git must never commit
├── README.md                  setup and usage notes
├── classbuild/                the application package
│   ├── __init__.py
│   ├── config.py              loads settings from .env
│   ├── course_config.py       form values + validation
│   ├── llm/                   talking to Groq
│   │   ├── __init__.py
│   │   ├── exceptions.py      one error class per failure
│   │   └── groq_client.py     the only file that calls Groq
│   ├── models/                Pydantic schemas
│   │   ├── __init__.py
│   │   ├── course.py          course outline schema
│   │   ├── lesson.py          lesson content schema
│   │   └── quiz.py            quiz schema
│   └── services/              business logic
│       ├── __init__.py
│       ├── structured_output.py  JSON request + one retry
│       ├── course_generator.py   outline generation
│       ├── lesson_generator.py   lesson generation
│       ├── quiz_generator.py     quiz generation
│       └── quiz_grader.py        local scoring (no AI)
├── scripts/
│   ├── __init__.py
│   └── test_groq_connection.py  manual connection check
└── tests/                     automated tests (no API key needed)
    ├── __init__.py
    ├── fixtures.py
    ├── test_app.py
    ├── test_course_generator.py
    ├── test_course_models.py
    ├── test_lesson_generator.py
    └── test_quiz.py
```

### The four layers

| Layer | Role |
|---|---|
| `app.py` | The screen. Draws widgets, reacts to buttons, keeps results in `st.session_state`. |
| `classbuild/services/` | The logic. Builds prompts, asks Groq for JSON, validates it. No Streamlit here. |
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

---

## How each step works

| Button | What happens | Groq calls |
|---|---|---|
| Generate Course | Form validated → prompt → JSON (strict schema) → `CourseOutline` validated against the requested lesson count and difficulty | 1 (+ at most 1 retry) |
| Generate Lesson Content | Lesson found in outline → prompt with the whole outline → `LessonContent` validated (number and title must match) | 1 per lesson (+ at most 1 retry) |
| Generate Quiz | Lesson content checked → prompt with the full lesson text → `Quiz` validated (5 questions, 4 distinct options, answer 0–3) | 1 per lesson (+ at most 1 retry) |
| Submit Answers | Scored in Python by `grade_quiz()` | 0 |
| Try Again | Result deleted, attempt counter +1, new empty widgets | 0 |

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

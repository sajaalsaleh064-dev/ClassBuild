"""Check by hand that the API key, model and network work.

Run from the project folder:
    python -m scripts.test_groq_connection
    python -m scripts.test_groq_connection "Your own prompt"
"""

from __future__ import annotations

import sys

from classbuild.llm import GroqClient, GroqClientError

SAMPLE_PROMPT = "Explain what a variable is in Python to a beginner in 3 bullet points."


def main() -> int:
    prompt = " ".join(sys.argv[1:]).strip() or SAMPLE_PROMPT
    try:
        client = GroqClient()
        print(f"Model:  {client.model}")
        print(f"Prompt: {prompt}\n")
        reply = client.generate(prompt)
    except GroqClientError as exc:
        print(f"[FAILED] {exc}")
        return 1
    print("[OK] Groq replied:\n")
    print(reply)
    return 0


if __name__ == "__main__":
    sys.exit(main())

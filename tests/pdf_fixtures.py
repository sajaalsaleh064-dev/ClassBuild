"""Build small PDFs in memory, so no binary fixture files are needed.

make_pdf(["text of page 1", None]) gives a two-page PDF whose second page has
no text (like a scanned, image-only page).
"""

from __future__ import annotations

import io

from pypdf import PdfReader, PdfWriter

PYTHON_PAGE_1 = (
    "Introduction to Python Programming\n"
    "\n"
    "Python is a high-level, general-purpose programming language. Python is dynamically typed: "
    "a variable does not have a fixed type, and the type is checked at run time when the program runs. "
    "The same variable can hold an integer first and a string later.\n"
    "\n"
    "Lists and tuples are sequence types. A list is mutable, so you can add, remove or change items "
    "after it is created. A tuple is immutable: once created, its items cannot be changed. "
    "Use a list for data that changes and a tuple for fixed records.\n"
    "\n"
    "Strings hold text and are written in quotes. Dictionaries store key and value pairs, "
    "so you can look up a value quickly by its key. Each key in a dictionary must be unique. "
    "Integers and floats are the numeric types; Python converts between them when needed. "
    "Comments start with a hash sign and are ignored when the program runs. "
    "Indentation is part of the syntax: code blocks are defined by their indentation level.\n"
)

PYTHON_PAGE_2 = (
    "Functions and Loops\n"
    "\n"
    "A function is defined with the def keyword and groups reusable code. "
    "Functions can take parameters and return values.\n"
    "\n"
    "A for loop repeats code for every item in a sequence such as a list or a string. "
    "A while loop repeats code as long as a condition is true.\n"
)


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _content_stream(text: str) -> bytes:
    lines = ["BT", "/F1 10 Tf", "40 800 Td", "12 TL"]
    for line in text.split("\n"):
        lines.append(f"({_escape(line)}) Tj T*")
    lines.append("ET")
    return "\n".join(lines).encode("latin-1", errors="replace")


def make_pdf(pages) -> bytes:
    """A string per text page, None for an image-only (textless) page."""
    objects: list[bytes] = []

    def add(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    catalog = add(b"")  # filled in later
    pages_obj = add(b"")
    font = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    page_ids = []
    for text in pages:
        if text is None:
            page_ids.append(add(b""))
            objects[page_ids[-1] - 1] = (
                f"<< /Type /Page /Parent {pages_obj} 0 R /MediaBox [0 0 595 842] "
                f"/Resources << >> >>"
            ).encode()
            continue
        stream = _content_stream(text)
        content = add(
            f"<< /Length {len(stream)} >>\nstream\n".encode() + stream + b"\nendstream"
        )
        page_ids.append(
            add(
                (
                    f"<< /Type /Page /Parent {pages_obj} 0 R /MediaBox [0 0 595 842] "
                    f"/Resources << /Font << /F1 {font} 0 R >> >> /Contents {content} 0 R >>"
                ).encode()
            )
        )

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[pages_obj - 1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode()
    objects[catalog - 1] = f"<< /Type /Catalog /Pages {pages_obj} 0 R >>".encode()

    out = io.BytesIO()
    out.write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(out.tell())
        out.write(f"{number} 0 obj\n".encode() + body + b"\nendobj\n")
    xref = out.tell()
    out.write(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode())
    for offset in offsets:
        out.write(f"{offset:010d} 00000 n \n".encode())
    out.write(
        f"trailer\n<< /Size {len(objects) + 1} /Root {catalog} 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    )
    return out.getvalue()


def make_encrypted_pdf(pages, user_password="secret") -> bytes:
    """An encrypted copy of make_pdf(pages). user_password="" opens without a password."""
    reader = PdfReader(io.BytesIO(make_pdf(pages)))
    writer = PdfWriter(clone_from=reader)
    writer.encrypt(user_password=user_password, owner_password="owner-password", algorithm="RC4-128")
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def python_pdf() -> bytes:
    """The two-page 'Introduction to Python Programming' test PDF."""
    return make_pdf([PYTHON_PAGE_1, PYTHON_PAGE_2])

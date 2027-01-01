"""Upload validation, page extraction and text cleaning with in-memory PDFs."""

import os
import unittest
from unittest import mock

from classbuild.rag import (
    MAX_FILE_SIZE_MB,
    CorruptedPDFError,
    EmptyFileError,
    EncryptedPDFError,
    FileTooLargeError,
    InvalidFileError,
    NoExtractableTextError,
    clean_text,
    extract_pages,
    fingerprint,
    process_pdf,
    validate_pdf_upload,
)
from tests.pdf_fixtures import (
    PYTHON_PAGE_1,
    make_encrypted_pdf,
    make_pdf,
    python_pdf,
)


class UploadValidationTests(unittest.TestCase):
    def test_empty_file(self):
        with self.assertRaises(EmptyFileError):
            validate_pdf_upload("notes.pdf", b"")

    def test_wrong_type(self):
        for name in ("notes.txt", "notes.docx", "notes", "", None):
            with self.subTest(name=name):
                with self.assertRaises(InvalidFileError):
                    validate_pdf_upload(name, python_pdf())

    def test_extension_any_case(self):
        validate_pdf_upload("NOTES.PDF", python_pdf())

    def test_oversized(self):
        data = b"%PDF-1.4\n" + b"0" * (MAX_FILE_SIZE_MB * 1024 * 1024)
        with self.assertRaises(FileTooLargeError):
            validate_pdf_upload("big.pdf", data)

    def test_not_a_pdf(self):
        with self.assertRaises(InvalidFileError):
            validate_pdf_upload("fake.pdf", b"Hello, I am plain text pretending to be a PDF.")


class ExtractionTests(unittest.TestCase):
    def test_text_pdf(self):
        document = process_pdf("python.pdf", python_pdf())
        self.assertEqual(document.page_count, 2)
        self.assertEqual(document.pages_with_text, 2)
        self.assertEqual(document.empty_pages, [])
        self.assertIn("dynamically typed", document.pages[0].text)
        self.assertIn("Functions and Loops", document.pages[1].text)

    def test_multi_page_chunk_pages(self):
        document = process_pdf("python.pdf", python_pdf())
        self.assertEqual({c.page_number for c in document.chunks}, {1, 2})
        self.assertGreaterEqual(document.chunk_count, 3)
        self.assertEqual(document.chunk_count, len(document.chunks))

    def test_mixed_image_and_text_pages(self):
        document = process_pdf("mixed.pdf", make_pdf(["Page one text.", None, "Page three text."]))
        self.assertEqual(document.page_count, 3)
        self.assertEqual(document.empty_pages, [2])
        self.assertEqual([c.chunk_id for c in document.chunks], ["p1-c1", "p3-c1"])

    def test_scanned_pdf_has_no_text(self):
        with self.assertRaises(NoExtractableTextError):
            process_pdf("scan.pdf", make_pdf([None, None]))

    def test_corrupted_pdf(self):
        data = python_pdf()[:200] + b"garbage" * 50
        with self.assertRaises(CorruptedPDFError):
            process_pdf("broken.pdf", data)

    def test_pageless_pdf(self):
        with self.assertRaises((CorruptedPDFError, NoExtractableTextError)):
            process_pdf("empty.pdf", make_pdf([]))

    def test_encrypted_pdf_with_password(self):
        with self.assertRaises(EncryptedPDFError):
            process_pdf("locked.pdf", make_encrypted_pdf(["Secret text."]))

    def test_encrypted_pdf_with_empty_password_opens(self):
        document = process_pdf("open.pdf", make_encrypted_pdf(["Readable text."], user_password=""))
        self.assertEqual(document.pages[0].text, "Readable text.")

    def test_statistics_and_fingerprint(self):
        data = python_pdf()
        document = process_pdf("python.pdf", data)
        words = sum(len(p.text.split()) for p in document.pages)
        self.assertEqual(document.word_count, words)
        self.assertEqual(document.char_count, sum(len(p.text) for p in document.pages))
        self.assertEqual(document.fingerprint, fingerprint(data))
        self.assertEqual(len(document.fingerprint), 64)
        self.assertEqual(document.file_size_bytes, len(data))
        self.assertEqual((document.chunk_size, document.chunk_overlap), (800, 150))
        other = process_pdf("python.pdf", make_pdf(["Different text."]))
        self.assertNotEqual(other.fingerprint, document.fingerprint)

    def test_one_failing_page_is_skipped(self):
        data = make_pdf(["Good page one.", "Bad page.", "Good page three."])
        from pypdf import PageObject

        original = PageObject.extract_text
        calls = {"n": 0}

        def flaky(page, *args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("broken page")
            return original(page, *args, **kwargs)

        with mock.patch.object(PageObject, "extract_text", flaky):
            with self.assertLogs("classbuild.rag.pdf_processor", level="WARNING"):
                pages = extract_pages(data)
        self.assertEqual([p.text for p in pages], ["Good page one.", "", "Good page three."])

    def test_no_groq_call_and_nothing_written(self):
        with mock.patch("classbuild.llm.groq_client.groq.Groq") as groq_sdk, \
                mock.patch("builtins.open", side_effect=AssertionError("no file access")), \
                mock.patch.object(os, "makedirs", side_effect=AssertionError("no folders")):
            process_pdf("python.pdf", python_pdf())
        groq_sdk.assert_not_called()


class CleanTextTests(unittest.TestCase):
    def test_whitespace_normalized(self):
        self.assertEqual(clean_text("Hello    world\t\tagain  "), "Hello world again")
        self.assertEqual(clean_text("a\r\nb\rc"), "a\nb\nc")
        self.assertEqual(clean_text("non\u00a0breaking"), "non breaking")

    def test_paragraphs_kept_but_blank_lines_limited(self):
        self.assertEqual(clean_text("One.\n\n\n\n\nTwo."), "One.\n\nTwo.")

    def test_code_indentation_kept(self):
        code = "def add(a, b):\n    return a + b"
        self.assertEqual(clean_text(code), code)

    def test_control_characters_removed_symbols_kept(self):
        self.assertEqual(clean_text("x\x00 = [1, 2]\x07 # ok {}"), "x = [1, 2] # ok {}")

    def test_unicode_nfc(self):
        self.assertEqual(clean_text("cafe\u0301"), "caf\u00e9")

    def test_empty(self):
        self.assertEqual(clean_text(""), "")
        self.assertEqual(clean_text(None), "")
        self.assertEqual(clean_text("\n\n  \n"), "")


class FixtureSanityTests(unittest.TestCase):
    def test_python_pdf_mentions_key_topics(self):
        self.assertIn("immutable", PYTHON_PAGE_1)


if __name__ == "__main__":
    unittest.main()

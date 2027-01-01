"""Session-state rules of document_state.py, tested on a plain dictionary."""

import unittest
from unittest import mock

from classbuild.rag import (
    COURSE_MATERIAL_KEY,
    DOC_KEY,
    INDEX_KEY,
    SEARCH_KEY,
    attach_material_to_course,
    clear_learning_material,
    material_for_course,
    process_pdf,
    sync_learning_material,
)
from classbuild.rag.document_state import GENERIC_PROCESSING_ERROR
from tests.pdf_fixtures import make_pdf, python_pdf


class SyncTests(unittest.TestCase):
    def test_same_file_processed_once(self):
        state = {}
        processor = mock.Mock(side_effect=process_pdf)
        upload = ("python.pdf", python_pdf())
        first = sync_learning_material(state, upload, processor)
        second = sync_learning_material(state, upload, processor)
        self.assertTrue(first.processed_now)
        self.assertFalse(second.processed_now)
        self.assertIs(second.document, first.document)
        self.assertEqual(processor.call_count, 1)

    def test_replaced_file_leaves_no_stale_document(self):
        state = {}
        sync_learning_material(state, ("python.pdf", python_pdf()))
        state[INDEX_KEY] = "old index"
        state[SEARCH_KEY] = "old results"
        status = sync_learning_material(state, ("other.pdf", make_pdf(["Cooking recipes."])))
        self.assertEqual(status.document.source_filename, "other.pdf")
        self.assertIs(state[DOC_KEY], status.document)
        self.assertNotIn(INDEX_KEY, state)
        self.assertNotIn(SEARCH_KEY, state)

    def test_replaced_by_invalid_file_clears_document(self):
        state = {}
        sync_learning_material(state, ("python.pdf", python_pdf()))
        status = sync_learning_material(state, ("scan.pdf", make_pdf([None])))
        self.assertIsNone(status.document)
        self.assertIsNotNone(status.error)
        self.assertNotIn(DOC_KEY, state)

    def test_removed_file_clears_everything(self):
        state = {}
        sync_learning_material(state, ("python.pdf", python_pdf()))
        state[INDEX_KEY] = "index"
        status = sync_learning_material(state, None)
        self.assertIsNone(status.document)
        self.assertNotIn(DOC_KEY, state)
        self.assertNotIn(INDEX_KEY, state)

    def test_failed_file_error_is_reused(self):
        state = {}
        processor = mock.Mock(side_effect=process_pdf)
        upload = ("scan.pdf", make_pdf([None]))
        first = sync_learning_material(state, upload, processor)
        second = sync_learning_material(state, upload, processor)
        self.assertIn("No text could be extracted", first.error)
        self.assertEqual(second.error, first.error)
        self.assertFalse(second.processed_now)
        self.assertEqual(processor.call_count, 1)

    def test_unexpected_errors_show_generic_message(self):
        state = {}
        processor = mock.Mock(side_effect=RuntimeError("internal details /secret/path"))
        with self.assertLogs("classbuild.rag.document_state", level="ERROR"):
            status = sync_learning_material(state, ("python.pdf", python_pdf()), processor)
        self.assertEqual(status.error, GENERIC_PROCESSING_ERROR)
        self.assertNotIn("secret", status.error)

    def test_clear_learning_material(self):
        state = {DOC_KEY: 1, INDEX_KEY: 2, SEARCH_KEY: 3, "other": 4}
        clear_learning_material(state)
        self.assertEqual(state, {"other": 4})


class CourseMaterialTests(unittest.TestCase):
    def test_course_linked_to_loaded_pdf(self):
        state = {}
        sync_learning_material(state, ("python.pdf", python_pdf()))
        attach_material_to_course(state)
        self.assertIs(material_for_course(state), state[DOC_KEY])

    def test_later_pdf_is_not_the_course_material(self):
        state = {}
        sync_learning_material(state, ("python.pdf", python_pdf()))
        attach_material_to_course(state)
        sync_learning_material(state, ("other.pdf", make_pdf(["Other text."])))
        self.assertIsNone(material_for_course(state))

    def test_course_without_pdf(self):
        state = {}
        attach_material_to_course(state)
        self.assertIsNone(state[COURSE_MATERIAL_KEY])
        sync_learning_material(state, ("python.pdf", python_pdf()))
        self.assertIsNone(material_for_course(state))


if __name__ == "__main__":
    unittest.main()

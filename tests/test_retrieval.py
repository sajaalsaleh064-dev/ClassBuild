"""EmbeddingService, cosine_similarity(), the retriever and search_state.py."""

import unittest
from unittest import mock

import numpy as np

from classbuild.rag import (
    DOC_KEY,
    INDEX_KEY,
    SEARCH_KEY,
    EmbeddingInputError,
    EmbeddingModelUnavailableError,
    EmbeddingResourceError,
    EmbeddingService,
    EmptyQueryError,
    IndexMismatchError,
    InvalidEmbeddingError,
    NoDocumentError,
    build_index,
    cosine_similarity,
    current_results,
    has_current_index,
    process_pdf,
    run_search,
    search,
    sync_learning_material,
    validate_embedding_matrix,
)
from classbuild.rag import embeddings as embeddings_module
from tests.embedding_fakes import BrokenEncoder, FakeEncoder
from tests.pdf_fixtures import make_pdf, python_pdf


def fake_service(encoder=None):
    return EmbeddingService(model=encoder or FakeEncoder(), model_name="fake-model")


def python_document():
    return process_pdf("python.pdf", python_pdf())


class EmbeddingServiceTests(unittest.TestCase):
    def test_output_shape_and_type(self):
        vectors = fake_service().embed_texts(["Python lists", "Kubernetes pods", "cooking"])
        self.assertEqual(vectors.shape, (3, 384))
        self.assertEqual(vectors.dtype, np.float32)
        self.assertEqual(fake_service().embed_query("Python").shape, (384,))

    def test_batched_in_one_call(self):
        encoder = FakeEncoder()
        fake_service(encoder).embed_texts([f"text {i}" for i in range(50)])
        self.assertEqual(len(encoder.calls), 1)

    def test_rejected_input(self):
        service = fake_service()
        for texts in ([], ["ok", ""], ["ok", "   "], "not a list", None, ["ok", 3]):
            with self.subTest(texts=texts):
                with self.assertRaises(EmbeddingInputError):
                    service.embed_texts(texts)
        for query in ("", "   ", None, 5):
            with self.subTest(query=query):
                with self.assertRaises(EmbeddingInputError):
                    service.embed_query(query)

    def test_model_failures_become_readable_errors(self):
        cases = [
            (BrokenEncoder(error=RuntimeError("cuda kaboom")), EmbeddingModelUnavailableError),
            (BrokenEncoder(error=MemoryError()), EmbeddingResourceError),
            (BrokenEncoder(output=np.zeros((1, 10))), InvalidEmbeddingError),
            (BrokenEncoder(output=np.zeros((1, 384))), InvalidEmbeddingError),
            (BrokenEncoder(output=np.full((1, 384), np.nan)), InvalidEmbeddingError),
            (BrokenEncoder(output=np.ones((2, 384))), InvalidEmbeddingError),
            (BrokenEncoder(output="garbage"), InvalidEmbeddingError),
        ]
        for encoder, error in cases:
            with self.subTest(error=error.__name__):
                with self.assertLogs("classbuild.rag.embeddings", level="WARNING") if error is EmbeddingModelUnavailableError else _nullcontext():
                    with self.assertRaises(error) as ctx:
                        fake_service(encoder).embed_texts(["hello"])
                self.assertNotIn("kaboom", str(ctx.exception))

    def test_missing_model_is_reported(self):
        load_model = embeddings_module.load_model
        load_model.cache_clear()
        with mock.patch.dict("sys.modules", {"sentence_transformers": None}):
            with self.assertRaises(EmbeddingModelUnavailableError) as ctx:
                EmbeddingService().embed_query("hello")
        self.assertIn("pip install", str(ctx.exception))
        load_model.cache_clear()

    def test_validate_matrix(self):
        out = validate_embedding_matrix([[1.0] * 384], expected_rows=1)
        self.assertEqual(out.dtype, np.float32)
        with self.assertRaises(InvalidEmbeddingError):
            validate_embedding_matrix(np.ones(384))
        with self.assertRaises(InvalidEmbeddingError):
            validate_embedding_matrix(np.full((1, 384), np.inf))


class _nullcontext:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class CosineSimilarityTests(unittest.TestCase):
    def test_known_values(self):
        matrix = np.array([[1, 0], [0, 1], [-1, 0], [1, 1]], dtype=float)
        scores = cosine_similarity([1, 0], matrix)
        np.testing.assert_allclose(scores, [1, 0, -1, 1 / np.sqrt(2)], atol=1e-7)

    def test_matches_manual_formula(self):
        rng = np.random.default_rng(0)
        q, m = rng.normal(size=8), rng.normal(size=(5, 8))
        manual = [float(np.dot(row, q) / (np.linalg.norm(row) * np.linalg.norm(q))) for row in m]
        np.testing.assert_allclose(cosine_similarity(q, m), manual, atol=1e-7)

    def test_zero_vectors_are_safe(self):
        scores = cosine_similarity([0, 0], np.array([[1.0, 0.0]]))
        self.assertEqual(scores.tolist(), [0.0])
        scores = cosine_similarity([1, 0], np.array([[0.0, 0.0], [2.0, 0.0]]))
        self.assertEqual(scores.tolist(), [0.0, 1.0])

    def test_dimension_mismatch(self):
        with self.assertRaises(ValueError):
            cosine_similarity([1, 0, 0], np.ones((2, 2)))


class RetrieverTests(unittest.TestCase):
    def setUp(self):
        self.document = python_document()
        self.service = fake_service()
        self.index = build_index(self.document, self.service)

    def test_top_k_ordering(self):
        results = search(self.index, self.document, "What is the difference between lists and tuples?", self.service)
        self.assertEqual(len(results), 3)
        self.assertEqual([r.rank for r in results], [1, 2, 3])
        scores = [r.score for r in results]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertEqual(results[0].page_number, 1)
        self.assertIn("immutable", results[0].text)
        self.assertEqual(len(search(self.index, self.document, "Python", self.service, top_k=1)), 1)

    def test_dynamic_typing_found_on_page_1(self):
        results = search(self.index, self.document, "What does dynamically typed mean in Python?", self.service)
        self.assertIn("dynamically typed", results[0].text)
        self.assertEqual(results[0].page_number, 1)

    def test_real_scores_and_unchanged_metadata(self):
        results = search(self.index, self.document, "function loop", self.service)
        best = results[0]
        chunk = self.document.get_chunk(best.chunk_id)
        self.assertEqual((best.text, best.page_number, best.chunk_index, best.source_filename),
                         (chunk.text, chunk.page_number, chunk.chunk_index, chunk.source_filename))
        expected = cosine_similarity(self.service.embed_query("function loop"), self.index.embeddings)
        self.assertAlmostEqual(best.score, float(expected.max()), places=6)

    def test_unrelated_question_scores_low(self):
        results = search(self.index, self.document, "How do Kubernetes pods work?", self.service)
        self.assertTrue(all(r.score < 0.30 for r in results))

    def test_stable_ties(self):
        document = process_pdf("same.pdf", make_pdf(["Python list.", "Python list.", "Python list."]))
        index = build_index(document, self.service)
        results = search(index, document, "Python list", self.service)
        self.assertEqual([r.page_number for r in results], [1, 2, 3])

    def test_index_from_another_document_refused(self):
        other = process_pdf("other.pdf", make_pdf(["Cooking with an oven."]))
        with self.assertRaises(IndexMismatchError):
            search(self.index, other, "oven", self.service)

    def test_empty_query_and_missing_document(self):
        with self.assertRaises(EmptyQueryError):
            search(self.index, self.document, "  ", self.service)
        with self.assertRaises(NoDocumentError):
            search(self.index, None, "Python", self.service)

    def test_index_is_read_only(self):
        with self.assertRaises(ValueError):
            self.index.embeddings[0, 0] = 5.0
        self.assertEqual(self.index.size, self.document.chunk_count)


class SearchStateTests(unittest.TestCase):
    def setUp(self):
        self.state = {}
        sync_learning_material(self.state, ("python.pdf", python_pdf()))
        self.encoder = FakeEncoder()
        self.service = fake_service(self.encoder)

    def test_embeddings_computed_once_per_pdf(self):
        first = run_search(self.state, "lists and tuples", self.service)
        chunks_embedded = self.encoder.texts_encoded
        second = run_search(self.state, "dynamic typing", self.service)
        self.assertTrue(first.index_built_now)
        self.assertFalse(second.index_built_now)
        # The second search embeds only the query.
        self.assertEqual(self.encoder.texts_encoded, chunks_embedded + 1)
        self.assertTrue(has_current_index(self.state, self.state[DOC_KEY], self.service))

    def test_results_stored_for_loaded_pdf(self):
        run_search(self.state, "lists and tuples", self.service)
        outcome = current_results(self.state)
        self.assertEqual(outcome.query, "lists and tuples")
        self.assertEqual(len(outcome.results), 3)

    def test_replacing_pdf_invalidates_index_and_results(self):
        run_search(self.state, "lists and tuples", self.service)
        sync_learning_material(self.state, ("other.pdf", make_pdf(["Cooking with an oven."])))
        self.assertNotIn(INDEX_KEY, self.state)
        self.assertIsNone(current_results(self.state))
        outcome = run_search(self.state, "oven", self.service)
        self.assertTrue(outcome.index_built_now)
        self.assertEqual(outcome.results[0].source_filename, "other.pdf")

    def test_removing_pdf_invalidates(self):
        run_search(self.state, "lists", self.service)
        sync_learning_material(self.state, None)
        self.assertIsNone(current_results(self.state))
        with self.assertRaises(NoDocumentError):
            run_search(self.state, "lists", self.service)

    def test_inputs_checked_before_embedding(self):
        run_search(self.state, "lists", self.service)
        calls = len(self.encoder.calls)
        with self.assertRaises(EmptyQueryError):
            run_search(self.state, "   ", self.service)
        self.assertEqual(len(self.encoder.calls), calls)
        self.assertNotIn(SEARCH_KEY, self.state)

    def test_stale_results_hidden(self):
        run_search(self.state, "lists", self.service)
        self.state[SEARCH_KEY]["fingerprint"] = "another-pdf"
        self.assertIsNone(current_results(self.state))


if __name__ == "__main__":
    unittest.main()

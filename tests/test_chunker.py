"""Unit tests for chunk_text() and chunk_pages()."""

import unittest

from classbuild.rag import DocumentChunk, PageText, chunk_pages, chunk_text


def sentences(count, start=0):
    return " ".join(f"This is sentence number {i} about Python lists." for i in range(start, start + count))


def assert_covered_in_order(test, text, chunks):
    """Every word of the text appears, in order, across the chunks."""
    position = 0
    for chunk in chunks:
        found = text.find(chunk, 0)
        test.assertNotEqual(found, -1, f"chunk is not a substring of the text: {chunk[:40]!r}")
        test.assertLessEqual(found, position + 1, "a gap between chunks")
        position = max(position, found + len(chunk))
    test.assertGreaterEqual(position, len(text.rstrip()))


class ChunkTextTests(unittest.TestCase):
    def test_size_limit(self):
        text = sentences(80)
        chunks = chunk_text(text, 800, 150)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 800)

    def test_overlap_between_consecutive_chunks(self):
        text = sentences(80)
        chunks = chunk_text(text, 800, 150)
        for first, second in zip(chunks, chunks[1:]):
            start_of_second = text.find(second)
            end_of_first = text.find(first) + len(first)
            overlap = end_of_first - start_of_second
            self.assertGreater(overlap, 100)
            self.assertLess(overlap, 200)

    def test_full_ordered_coverage(self):
        text = sentences(120)
        assert_covered_in_order(self, text, chunk_text(text, 500, 100))

    def test_prefers_paragraph_breaks(self):
        first = sentences(9)
        text = first + "\n\n" + sentences(9, start=100)
        chunks = chunk_text(text, 800, 150)
        self.assertEqual(chunks[0], first)

    def test_prefers_sentence_ends(self):
        text = sentences(40)
        for chunk in chunk_text(text, 800, 150)[:-1]:
            self.assertTrue(chunk.endswith("."), chunk[-30:])

    def test_empty_and_short_text(self):
        self.assertEqual(chunk_text(""), [])
        self.assertEqual(chunk_text("   \n  "), [])
        self.assertEqual(chunk_text(None), [])
        self.assertEqual(chunk_text("  Short text.  "), ["Short text."])

    def test_one_very_long_word(self):
        text = "x" * 2000
        chunks = chunk_text(text, 800, 150)
        self.assertTrue(all(len(c) <= 800 for c in chunks))
        self.assertEqual(chunks[0], "x" * 800)
        self.assertEqual(chunks[-1][-1], "x")

    def test_no_duplicate_tail_chunk(self):
        text = sentences(30)
        chunks = chunk_text(text, 800, 150)
        self.assertEqual(len(chunks), len(set(chunks)))
        last, before = chunks[-1], chunks[-2]
        self.assertNotIn(last, before)

    def test_zero_overlap(self):
        text = sentences(40)
        chunks = chunk_text(text, 400, 0)
        self.assertEqual(" ".join(chunks).split(), text.split())

    def test_invalid_settings(self):
        for size, overlap in ((0, 0), (-5, 0), (100, 100), (100, 150), (100, -1), (100.0, 10), (True, 0)):
            with self.subTest(size=size, overlap=overlap):
                with self.assertRaises(ValueError):
                    chunk_text("some text", size, overlap)


class ChunkPagesTests(unittest.TestCase):
    def test_ids_and_page_metadata(self):
        pages = [PageText(page_number=1, text=sentences(30)), PageText(page_number=3, text="Short page.")]
        chunks = chunk_pages(pages, "notes.pdf")
        self.assertTrue(all(isinstance(c, DocumentChunk) for c in chunks))
        page1 = [c for c in chunks if c.page_number == 1]
        self.assertEqual([c.chunk_id for c in page1], [f"p1-c{i}" for i in range(1, len(page1) + 1)])
        self.assertEqual([c.chunk_index for c in page1], list(range(1, len(page1) + 1)))
        self.assertEqual(chunks[-1].chunk_id, "p3-c1")
        self.assertEqual(chunks[-1].page_number, 3)
        self.assertTrue(all(c.source_filename == "notes.pdf" for c in chunks))
        ids = [c.chunk_id for c in chunks]
        self.assertEqual(len(ids), len(set(ids)))

    def test_chunks_never_span_pages(self):
        pages = [
            PageText(page_number=1, text="Alpha " * 50),
            PageText(page_number=2, text="Beta " * 50),
        ]
        for chunk in chunk_pages(pages, "x.pdf", 120, 20):
            word = "Alpha" if chunk.page_number == 1 else "Beta"
            self.assertEqual(set(chunk.text.split()), {word})

    def test_empty_pages_produce_no_chunks(self):
        pages = [PageText(page_number=1, text=""), PageText(page_number=2, text="Hello.")]
        chunks = chunk_pages(pages, "x.pdf")
        self.assertEqual([c.chunk_id for c in chunks], ["p2-c1"])
        self.assertEqual(chunks[0].char_count, len("Hello."))


if __name__ == "__main__":
    unittest.main()

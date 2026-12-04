"""Tests for the retrieval step (offline, deterministic)."""
import os, sys, unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import agent, retrieval  # noqa: E402

DOCS = agent.load_docs()
INDEX = retrieval.Index(DOCS)


def top_doc(q, method="hybrid"):
    return INDEX.search(q, 4, method)["results"][0]["document"]


class Chunking(unittest.TestCase):
    def test_every_line_of_every_document_is_in_some_chunk(self):
        for name, text in DOCS.items():
            lines = [l.strip() for l in text.splitlines() if l.strip()][1:]
            joined = "\n".join(c.text for c in INDEX.chunks if c.doc == name)
            for line in lines:
                self.assertIn(line, joined, f"{name}: {line[:40]}")

    def test_chunks_are_small_and_overlap(self):
        refund = [c for c in INDEX.chunks if c.doc == "refund_withdrawal_policy.txt"]
        self.assertGreater(len(refund), 1)
        self.assertTrue(all(len(c.lines) <= 3 for c in refund))
        self.assertLess(refund[1].start, refund[0].end)  # neighbouring chunks share a line


class Text(unittest.TestCase):
    def test_indian_number_format_and_stemming(self):
        self.assertIn("120000", retrieval.tokens("Rs 1,20,000"))
        self.assertEqual(retrieval.stem("refunds"), retrieval.stem("refunded"))
        self.assertEqual(retrieval.stem("classes"), "class")

    def test_thesaurus_adds_policy_words(self):
        qt = retrieval.tokens("dorm cost")
        self.assertIn("hostel", retrieval.expansions("dorm cost", qt))


class Ranking(unittest.TestCase):
    def test_plain_questions(self):
        cases = {
            "What is the yearly tuition for BBA?": "fee_structure.txt",
            "How much refund do I get if I withdraw 10 days before classes start?": "refund_withdrawal_policy.txt",
            "Is the admissions helpdesk open on Sundays?": "support_hours.txt",
            "Who can take lateral entry into B.Tech?": "lateral_entry.txt",
            "How many hostel beds are there?": "hostel_admission.txt",
        }
        for q, doc in cases.items():
            self.assertEqual(top_doc(q), doc, q)

    def test_typos_and_other_wording(self):
        self.assertEqual(top_doc("wat is the fess for bba"), "fee_structure.txt")
        self.assertEqual(top_doc("cancel my seat and get money back"), "refund_withdrawal_policy.txt")
        self.assertEqual(top_doc("installment penalty if I pay late"), "fee_payment_installments.txt")

    def test_every_method_returns_something_for_a_policy_question(self):
        for m in ("bm25", "ngram", "hybrid", "hybrid_doc"):
            self.assertTrue(INDEX.search("tuition fee", 4, m)["results"], m)

    def test_results_are_merged_spans_without_repeated_lines(self):
        for r in INDEX.search("refund withdraw classes begin", 4)["results"]:
            lines = r["text"].splitlines()
            self.assertEqual(len(lines), len(set(lines)))

    def test_nothing_matches_gibberish(self):
        res = INDEX.search("zzzz qqqq", 4)
        self.assertEqual(res["results"], [])
        self.assertEqual(retrieval.render_context(res), "(no policy excerpt matched the search)")


class Abstention(unittest.TestCase):
    def test_unanswerable_questions_are_flagged_weak(self):
        for q in ("What is on the cafeteria menu this week?", "What is the average placement package?",
                  "Who is the vice chancellor of Atlas?"):
            self.assertEqual(INDEX.search(q, 4)["match"], "weak", q)

    def test_clear_policy_question_is_strong(self):
        self.assertEqual(INDEX.search("How many hostel beds are there?", 4)["match"], "strong")


if __name__ == "__main__":
    unittest.main()

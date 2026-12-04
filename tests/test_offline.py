"""Tests for the keyword-only mode (offline.py): deterministic, no key, no network."""
import importlib, os, sys, unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import agent, offline, retrieval, tools_stub  # noqa: E402

DOCS = agent.load_docs()
INDEX = retrieval.Index(DOCS)


def ask(q):
    r = offline.answer(q, DOCS, INDEX)
    r.pop("_trace", None)
    return r


class Base(unittest.TestCase):
    def setUp(self):
        importlib.reload(tools_stub)


class Tools(Base):
    def test_seats(self):
        r = ask("How many BCA seats are available?")
        self.assertIn("15 seats", r["answer"]); self.assertEqual(r["source"], "tool: check_seat_availability")
        r = ask("Are there seats in B.Tech CSE?")
        self.assertIn("No seats are left", r["answer"]); self.assertIn("12", r["answer"])
        self.assertIn("7 seats", ask("Is there a seat in B.Tech AI and Data Science?")["answer"])

    def test_seat_question_without_a_programme_asks(self):
        r = ask("How many seats are available?")
        self.assertEqual(r["source"], "none"); self.assertIn("Which programme", r["answer"])

    def test_the_seat_confirmation_fee_is_a_policy_question_not_a_seat_lookup(self):
        r = ask("How long do I have to pay the seat confirmation fee after the offer letter?")
        self.assertIn("7 days", r["answer"]); self.assertNotIn("tool:", r["source"])

    def test_ticket_status_and_application_status(self):
        self.assertIn("Resolved", ask("What is the status of my ticket TKT-5002?")["answer"])
        r = ask("What is the status of application APP1002?")
        self.assertIn("Rohan Patil", r["answer"]); self.assertEqual(r["source"], "tool: check_application_status")

    def test_unknown_id_reports_not_found(self):
        self.assertIn("No application found", ask("What is the status of APP9999?")["answer"])

    def test_refund_status_and_pending_documents(self):
        r = ask("Where is the refund for APP1005?")
        self.assertIn("20,000", r["answer"]); self.assertIn("Processing", r["answer"])
        self.assertIn("graduation marksheet", ask("Which documents are still pending for APP1003?")["answer"])

    def test_raising_a_ticket(self):
        r = ask("Please raise a ticket: my fee payment of Rs 25,000 is not showing in my account.")
        self.assertEqual(r["source"], "tool: raise_ticket"); self.assertIn("Fee Desk", r["answer"])


class Withdraw(Base):
    def test_a_clear_command_withdraws(self):
        r = ask("Please withdraw my application APP1003, I got admission elsewhere.")
        self.assertEqual(r["source"], "tool: withdraw_application")
        self.assertEqual(tools_stub._APPLICATIONS["APP1003"]["status"], "Withdrawn")

    def test_questions_and_hypotheticals_never_withdraw(self):
        for q in ("My ID is APP1004. If I withdraw now, how much refund will I get? Do not withdraw yet.",
                  "What happens if I withdraw APP1004?", "How much refund would I get if I withdrew APP1004?",
                  "If I withdraw APP1004 what do I get back?"):
            ask(q)
            self.assertEqual(tools_stub._APPLICATIONS["APP1004"]["status"], "Seat Confirmed", q)

    def test_withdraw_without_an_id_asks_and_does_nothing(self):
        r = ask("Withdraw my application.")
        self.assertEqual(r["source"], "none"); self.assertIn("application ID", r["answer"])
        self.assertTrue(all(a["status"] != "Withdrawn" or k == "APP1005" for k, a in tools_stub._APPLICATIONS.items()))


class Refund(Base):
    def test_the_refund_is_calculated_from_the_application_and_the_policy(self):
        r = ask("My ID is APP1004. If I withdraw now, how much refund will I get? Do not withdraw yet.")
        self.assertIn("20,000", r["answer"]); self.assertIn("Nothing has been withdrawn", r["answer"])
        self.assertEqual(r["source"], "document: refund_withdrawal_policy.txt + tool: check_application_status")
        self.assertIn("7,500", ask("APP1006 here. If I withdraw now, how much refund would I get? Do not withdraw.")["answer"])

    def test_no_fee_paid_means_nothing_to_refund(self):
        self.assertIn("nothing to refund", ask("My ID is APP1001. If I withdraw, what refund would I get?")["answer"])

    def test_the_refund_rules_are_read_from_the_document(self):
        rules, charge = offline.refund_rules(DOCS["refund_withdrawal_policy.txt"])
        self.assertEqual(charge, 5000)
        self.assertEqual([offline.refund_bracket(d, rules)[0] for d in (20, 15, 14, 8, 7, 1, 0)], [100, 100, 75, 75, 50, 50, 0])


class AskOrAbstain(Base):
    def test_a_bare_status_question_asks_for_the_id(self):
        r = ask("What is the status?")
        self.assertEqual(r["source"], "none"); self.assertIn("application ID", r["answer"])

    def test_a_fee_question_without_a_programme_asks(self):
        self.assertIn("Which programme", ask("How much is the fee?")["answer"])

    def test_unanswerable_questions_get_the_standard_contact_reply(self):
        for q in ("What is on the cafeteria menu this week?", "What is the average placement package?", "Is there a swimming pool on campus?"):
            r = ask(q)
            self.assertEqual(r["source"], "none", q); self.assertIn("1800-000-0000", r["answer"], q)


class Policy(Base):
    def test_policy_answers_come_from_document_sentences(self):
        r = ask("What is the yearly tuition for BBA?")
        self.assertIn("1,20,000", r["answer"]); self.assertIn("fee_structure.txt", r["source"])
        r = ask("Can I pay my fees in cash?")
        self.assertIn("Cash is not accepted", r["answer"])
        self.assertIn("Closed on Sundays", ask("Is the admissions helpdesk open on Sundays?")["answer"])

    def test_a_when_question_gets_a_date_not_a_look_alike_sentence(self):
        r = ask("When do classes start?")
        self.assertIn("first Monday of August", r["answer"])
        self.assertEqual(r["source"], "document: application_deadlines.txt")
        self.assertIn("31 July", ask("When does round 2 close?")["answer"])

    def test_how_long_gets_a_duration(self):
        self.assertIn("5 working days", ask("How long does the application review take?")["answer"])

    def test_it_is_fast(self):
        import time
        t = time.perf_counter()
        for _ in range(20):
            ask("What is the yearly tuition for BBA?")
        self.assertLess((time.perf_counter() - t) / 20, 0.05)  # well under 50 ms per question


class Integration(Base):
    def test_offline_mode_returns_the_normal_shape_and_records_a_trace(self):
        r = agent.answer_query("How many BCA seats are available?", mode="offline")
        self.assertEqual(set(r), {"query", "answer", "source", "confidence_or_reasoning"})
        self.assertEqual(agent.LAST_TRACE["timing"]["llm_calls"], 0)

    def test_with_no_key_at_all_the_keyword_mode_is_used(self):
        old = agent.provider_config
        agent.provider_config = lambda env=None: None
        try:
            self.assertIn("15 seats", agent.answer_query("How many BCA seats are available?")["answer"])
        finally:
            agent.provider_config = old

    def test_a_failing_model_falls_back_only_when_asked(self):
        class Broken:
            class chat:
                class completions:
                    @staticmethod
                    def create(**kw):
                        raise RuntimeError("service down")
        with self.assertRaises(RuntimeError):
            agent.answer_query("How many BCA seats are available?", client=Broken(), docs=DOCS)
        r = agent.answer_query("How many BCA seats are available?", client=Broken(), docs=DOCS, fallback=True)
        self.assertIn("15 seats", r["answer"]); self.assertIn("language model was unavailable", r["confidence_or_reasoning"])


if __name__ == "__main__":
    unittest.main()

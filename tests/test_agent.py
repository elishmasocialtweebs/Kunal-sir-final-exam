"""Offline tests: the model is replaced by a scripted fake, so no API key or network is needed.
They check OUR code (tool routing, guard, source building, output shape), not the model's wording.
Run:  python -m unittest discover -s tests -v   (from the project folder)"""
import importlib, json, os, sys, tempfile, unittest
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import agent, run, tools_stub  # noqa: E402

DOCS = agent.load_docs()


def tool(name, inp, i="t1"):
    return NS(type="tool_use", name=name, input=inp, id=i)


def submit(answer="ok", docs=(), tools=(), reasoning="r", i="s1"):
    return tool("submit_answer", {"answer": answer, "documents_used": list(docs), "tools_used": list(tools), "reasoning": reasoning}, i)


class Fake:
    """Returns the scripted turns one by one and remembers what it was sent."""
    def __init__(self, turns):
        self.turns, self.sent = list(turns), []
        self.messages = self

    def create(self, **kw):
        self.sent.append(list(kw["messages"]))  # snapshot: the agent keeps appending to the same list
        return NS(content=self.turns.pop(0))


def ask(query, turns):
    fake = Fake(turns)
    return agent.answer_query(query, client=fake, docs=DOCS), fake


class Base(unittest.TestCase):
    def setUp(self):
        importlib.reload(tools_stub)  # fresh in-memory backend for every test


class SourceBuilding(Base):
    def test_variants(self):
        calls = [agent.Call("check_application_status", {}, {}, True)]
        self.assertEqual(agent.build_source([], [], calls, DOCS), "none")
        self.assertEqual(agent.build_source(["fee_structure.txt"], [], [], DOCS), "document: fee_structure.txt")
        self.assertEqual(agent.build_source(["docs/fee_structure"], [], [], DOCS), "document: fee_structure.txt")
        self.assertEqual(agent.build_source(["refund_withdrawal_policy.txt"], ["check_application_status"], calls, DOCS),
                         "document: refund_withdrawal_policy.txt + tool: check_application_status")

    def test_invented_document_or_tool_is_dropped(self):
        self.assertEqual(agent.build_source(["made_up.txt"], ["check_seat_availability"], [], DOCS), "none")

    def test_blocked_or_failed_tool_not_counted(self):
        calls = [agent.Call("withdraw_application", {}, {}, False)]
        self.assertEqual(agent.build_source([], ["withdraw_application"], calls, DOCS), "none")


class Calculator(Base):
    def test_math(self):
        self.assertEqual(agent.calculate("25000*100/100-5000")["result"], 20000)
        self.assertEqual(agent.calculate("90,000 + 30,000")["result"], 120000)
        self.assertEqual(agent.calculate("25000*0.75-5000")["result"], 13750)

    def test_rejects_code(self):
        self.assertIn("error", agent.calculate("__import__('os').system('ls')"))
        self.assertIn("error", agent.calculate("1/0"))


class WithdrawGuard(Base):
    def test_cases(self):
        g = agent.guard_withdraw
        ok = {"application_id": "APP1003"}
        self.assertIsNone(g("Please withdraw my application APP1003, I got admission elsewhere.", ok))
        self.assertIsNotNone(g("My ID is APP1004. If I withdraw now, how much refund will I get? Do not withdraw yet.", {"application_id": "APP1004"}))
        self.assertIsNotNone(g("If I withdraw APP1004 what refund do I get?", {"application_id": "APP1004"}))
        self.assertIsNotNone(g("Please withdraw my application", {"application_id": "APP1003"}))  # ID not in query
        self.assertIsNotNone(g("What is the status of APP1003?", ok))  # no withdraw intent


class AgentFlows(Base):
    def test_document_question(self):
        r, _ = ask("What is the yearly tuition for BBA?", [[submit("Rs 1,20,000 per year.", ["fee_structure.txt"])]])
        self.assertEqual(r["source"], "document: fee_structure.txt")
        self.assertEqual(set(r), {"query", "answer", "source", "confidence_or_reasoning"})

    def test_tool_question_uses_real_backend(self):
        r, fake = ask("How many BCA seats are available?", [
            [tool("check_seat_availability", {"program": "BCA"})],
            [submit("15 seats are available.", [], ["check_seat_availability"])]])
        self.assertEqual(r["source"], "tool: check_seat_availability")
        result_sent = fake.sent[1][-1]["content"][0]["content"]
        self.assertEqual(json.loads(result_sent)["seats"], 15)

    def test_mixed_question(self):
        r, _ = ask("My ID is APP1004. If I withdraw now, how much refund will I get?", [
            [tool("check_application_status", {"application_id": "APP1004"})],
            [tool("calculate", {"expression": "25000*100/100-5000"})],
            [submit("Rs 20,000.", ["refund_withdrawal_policy.txt"], ["check_application_status"])]])
        self.assertEqual(r["source"], "document: refund_withdrawal_policy.txt + tool: check_application_status")

    def test_hypothetical_withdraw_is_blocked_and_state_unchanged(self):
        q = "My ID is APP1004. If I withdraw now, how much refund will I get? Do not withdraw yet."
        r, fake = ask(q, [
            [tool("withdraw_application", {"application_id": "APP1004"})],
            [submit("Refund would be Rs 20,000; nothing was withdrawn.", ["refund_withdrawal_policy.txt"], ["withdraw_application"])]])
        self.assertEqual(tools_stub._APPLICATIONS["APP1004"]["status"], "Seat Confirmed")
        self.assertTrue(json.loads(fake.sent[1][-1]["content"][0]["content"])["blocked"])
        self.assertEqual(r["source"], "document: refund_withdrawal_policy.txt")
        self.assertIn("Safety guard", r["confidence_or_reasoning"])

    def test_real_withdraw_executes(self):
        r, _ = ask("Please withdraw my application APP1003, I got admission elsewhere.", [
            [tool("withdraw_application", {"application_id": "APP1003", "reason": "admission elsewhere"})],
            [submit("The withdrawal for APP1003 has been recorded.", [], ["withdraw_application"])]])
        self.assertEqual(tools_stub._APPLICATIONS["APP1003"]["status"], "Withdrawn")
        self.assertEqual(r["source"], "tool: withdraw_application")

    def test_ambiguous_asks_and_source_none(self):
        r, _ = ask("What is the status?", [[submit("Which application or ticket ID do you mean?")]])
        self.assertEqual(r["source"], "none")

    def test_tool_error_does_not_crash(self):
        r, fake = ask("status?", [
            [tool("check_application_status", {"wrong_arg": "x"})],
            [submit("Please give your application ID.")]])
        self.assertIn("error", json.loads(fake.sent[1][-1]["content"][0]["content"]))
        self.assertEqual(r["source"], "none")

    def test_submit_in_same_turn_as_tool_is_not_accepted(self):
        r, _ = ask("How many BCA seats?", [
            [tool("check_seat_availability", {"program": "BCA"}, "a"), submit("guess", [], ["check_seat_availability"], i="b")],
            [submit("15 seats.", [], ["check_seat_availability"])]])
        self.assertEqual(r["answer"], "15 seats.")

    def test_no_submit_falls_back_safely(self):
        r, _ = ask("hello", [[NS(type="text", text="hi")], [NS(type="text", text="hi again")]])
        self.assertEqual(r["source"], "none")
        self.assertEqual(set(r), {"query", "answer", "source", "confidence_or_reasoning"})


class Cli(Base):
    def test_cli_writes_one_object_per_query_even_on_error(self):
        orig = run.answer_query
        run.answer_query = lambda q: (_ for _ in ()).throw(RuntimeError("boom")) if q == "bad" else \
            {"query": q, "answer": "a", "source": "none", "confidence_or_reasoning": "r"}
        try:
            with tempfile.TemporaryDirectory() as d:
                qf, of = os.path.join(d, "q.json"), os.path.join(d, "o.json")
                json.dump(["good", "bad"], open(qf, "w"))
                sys.argv = ["run.py", "--queries", qf, "--out", of]
                run.main()
                out = json.load(open(of))
        finally:
            run.answer_query = orig
        self.assertEqual([o["query"] for o in out], ["good", "bad"])
        self.assertEqual(out[1]["source"], "none")


if __name__ == "__main__":
    unittest.main()

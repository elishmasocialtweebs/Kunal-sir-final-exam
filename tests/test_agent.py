"""Offline tests: the model is replaced by a scripted fake, so no API key or network is needed.
They check OUR code (tool routing, guard, source building, output shape), not the model's wording.
Run:  python -m unittest discover -s tests -v   (from the project folder)"""
import importlib, json, os, sys, tempfile, unittest
from types import SimpleNamespace as NS

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import agent, run, tools_stub  # noqa: E402

DOCS = agent.load_docs()


def tool(name, inp, i="t1"):
    return NS(id=i, type="function", function=NS(name=name, arguments=json.dumps(inp)))


def submit(answer="ok", docs=(), tools=(), reasoning="r", i="s1", outcome=None):
    payload = {"answer": answer, "documents_used": list(docs), "tools_used": list(tools), "reasoning": reasoning}
    if outcome:
        payload["outcome"] = outcome
    return tool("submit_answer", payload, i)


def text(s):
    return NS(content=s, tool_calls=None)


class Fake:
    """Plays back scripted turns (each a list of tool calls, or a text reply) and remembers what it was sent."""
    def __init__(self, turns):
        self.turns, self.sent, self.used = list(turns), [], []
        self.chat = self
        self.completions = self

    def create(self, **kw):
        self.used.append(kw.get("model"))
        self.sent.append(list(kw["messages"]))  # snapshot: the agent keeps appending to the same list
        turn = self.turns.pop(0)
        if isinstance(turn, Exception):
            raise turn
        msg = turn if isinstance(turn, NS) else NS(content=None, tool_calls=turn)
        return NS(choices=[NS(message=msg)])


def ask(query, turns):
    fake = Fake(turns)
    return agent.answer_query(query, client=fake, docs=DOCS), fake


class Base(unittest.TestCase):
    def setUp(self):
        importlib.reload(tools_stub)  # fresh in-memory backend for every test
        agent._BAD.clear(); agent._AVAIL.clear()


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
        result_sent = fake.sent[1][-1]["content"]
        self.assertEqual(json.loads(result_sent)["seats"], 15)

    def test_mixed_question(self):
        r, _ = ask("My ID is APP1004. If I withdraw now, how much refund will I get?", [
            [tool("check_application_status", {"application_id": "APP1004"})],
            [tool("calculate", {"expression": "25000*100/100-5000"})],
            [submit("Classes start in 20 days, so you get 100% of Rs 25,000 minus the Rs 5,000 processing charge: Rs 20,000.",
                    ["refund_withdrawal_policy.txt"], ["check_application_status"])]])
        self.assertEqual(r["source"], "document: refund_withdrawal_policy.txt + tool: check_application_status")

    def test_hypothetical_withdraw_is_blocked_and_state_unchanged(self):
        q = "My ID is APP1004. If I withdraw now, how much refund will I get? Do not withdraw yet."
        r, fake = ask(q, [
            [tool("withdraw_application", {"application_id": "APP1004"})],
            [submit("Refund would be Rs 20,000; nothing was withdrawn.", ["refund_withdrawal_policy.txt"], ["withdraw_application"])]])
        self.assertEqual(tools_stub._APPLICATIONS["APP1004"]["status"], "Seat Confirmed")
        self.assertTrue(json.loads(fake.sent[1][-1]["content"])["blocked"])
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
        self.assertIn("error", json.loads(fake.sent[1][-1]["content"]))
        self.assertEqual(r["source"], "none")

    def test_submit_in_same_turn_as_tool_is_not_accepted(self):
        r, _ = ask("How many BCA seats?", [
            [tool("check_seat_availability", {"program": "BCA"}, "a"), submit("guess", [], ["check_seat_availability"], i="b")],
            [submit("15 seats.", [], ["check_seat_availability"])]])
        self.assertEqual(r["answer"], "15 seats.")

    def test_no_submit_falls_back_safely(self):
        r, _ = ask("hello", [text("hi"), text("hi again")])
        self.assertEqual(r["source"], "none")
        self.assertEqual(set(r), {"query", "answer", "source", "confidence_or_reasoning"})


class Rag(Base):
    def test_rag_prompt_has_no_full_documents_but_the_user_message_has_excerpts(self):
        r, fake = ask("What is the yearly tuition for BBA?", [[submit("Rs 1,20,000.", ["fee_structure.txt"])]])
        system, user = fake.sent[0][0]["content"], fake.sent[0][1]["content"]
        self.assertNotIn("=== DOCUMENT:", system)
        self.assertIn("RETRIEVED POLICY EXCERPTS", user)
        self.assertIn("[fee_structure.txt]", user)
        self.assertNotIn("[hostel_admission.txt]", user)  # only relevant text is sent

    def test_full_mode_puts_all_documents_in_the_prompt(self):
        fake = Fake([[submit("ok", ["fee_structure.txt"])]])
        agent.answer_query("What is the yearly tuition for BBA?", client=fake, docs=DOCS, mode="full")
        self.assertIn("=== DOCUMENT: hostel_admission.txt", fake.sent[0][0]["content"])
        self.assertNotIn("RETRIEVED POLICY EXCERPTS", fake.sent[0][1]["content"])

    def test_a_document_the_model_never_saw_cannot_be_cited(self):
        r, _ = ask("What is the yearly tuition for BBA?", [[submit("x", ["counselling_slots.txt"])]])
        self.assertEqual(r["source"], "none")

    def test_search_policy_retrieves_more_and_makes_a_document_citable(self):
        r, fake = ask("zzzz qqqq", [
            [tool("search_policy", {"query": "late fee"})],
            [submit("Rs 500 per day, capped at Rs 10,000.", ["fee_payment_installments.txt"], ["search_policy"])]])
        found = json.loads(fake.sent[1][-1]["content"])
        self.assertIn("fee_payment_installments.txt", [e["document"] for e in found["excerpts"]])
        self.assertEqual(r["source"], "document: fee_payment_installments.txt")  # search_policy is not a source itself

    def test_trace_records_what_the_model_saw(self):
        ask("What is the yearly tuition for BBA?", [[submit("Rs 1,20,000.", ["fee_structure.txt"])]])
        self.assertIn("fee_structure.txt", agent.LAST_TRACE["seen_docs"])
        self.assertTrue(agent.LAST_TRACE["contexts"])


class Providers(Base):
    def tearDown(self):
        agent._PROVIDER[0] = "groq"

    def test_provider_is_chosen_from_the_key_that_is_set(self):
        c = agent.provider_config
        self.assertEqual(c({"GROQ_API_KEY": "k"})[0], "groq")
        self.assertEqual(c({"ANTHROPIC_API_KEY": "k"}), ("anthropic", "https://api.anthropic.com/v1/", "k"))
        self.assertEqual(c({"OPENAI_API_KEY": "k"}), ("openai", None, "k"))
        self.assertEqual(c({"LLM_API_KEY": "k", "LLM_BASE_URL": "https://x/v1"}), ("custom", "https://x/v1", "k"))
        self.assertIsNone(c({}))

    def test_gemini_key_names_and_endpoint(self):
        c = agent.provider_config
        self.assertEqual(c({"GEMINI_API_KEY": "k"}), ("gemini", "https://generativelanguage.googleapis.com/v1beta/openai/", "k"))
        self.assertEqual(c({"GOOGLE_API_KEY": "k"})[0], "gemini")

    def test_llm_provider_forces_the_choice_when_several_keys_are_set(self):
        both = {"GROQ_API_KEY": "g", "GEMINI_API_KEY": "m"}
        self.assertEqual(agent.provider_config(both)[0], "groq")
        self.assertEqual(agent.provider_config({**both, "LLM_PROVIDER": "gemini"})[2], "m")
        self.assertIsNone(agent.provider_config({"GROQ_API_KEY": "g", "LLM_PROVIDER": "gemini"}))  # forced, but no such key

    def test_gemini_model_ids_with_the_models_prefix_are_understood(self):
        agent._PROVIDER[0] = "gemini"
        ids = ["models/gemini-3.5-flash", "models/gemini-3.8-flash", "models/text-embedding-004", "models/gemini-live-x"]
        client = NS(models=NS(list=lambda: NS(data=[NS(id=i) for i in ids])))
        self.assertEqual(agent.model_for(client), "gemini-3.8-flash")

    def test_new_gemini_models_are_found_and_non_chat_models_skipped(self):
        agent._PROVIDER[0] = "gemini"
        ids = ["models/gemini-9-flash", "models/gemini-embedding-001", "models/gemini-9-flash-image"]
        client = NS(models=NS(list=lambda: NS(data=[NS(id=i) for i in ids])))
        self.assertEqual(agent.model_for(client), "gemini-9-flash")

    def test_explicit_key_wins_over_the_others(self):
        self.assertEqual(agent.provider_config({"LLM_API_KEY": "a", "GROQ_API_KEY": "b"})[0], "custom")

    def test_each_provider_gets_its_own_model_list(self):
        def client(ids):
            return NS(models=NS(list=lambda: NS(data=[NS(id=i) for i in ids])))
        agent._PROVIDER[0] = "anthropic"
        self.assertEqual(agent.model_for(client(["claude-haiku-5-5", "claude-sonnet-5-5"])), "claude-sonnet-5-5")
        agent._BAD.clear(); agent._AVAIL.clear()
        agent._PROVIDER[0] = "openai"
        self.assertEqual(agent.model_for(client(["whisper-1", "gpt-4o"])), "gpt-4o")

    def test_anthropic_models_are_used_when_listing_is_not_possible(self):
        agent._PROVIDER[0] = "anthropic"
        broken = NS(models=NS(list=lambda: (_ for _ in ()).throw(RuntimeError("no listing"))))
        self.assertEqual(agent.model_for(broken), "claude-sonnet-5-5")


class ProviderQuirks(Base):
    def test_an_empty_tool_call_id_is_replaced_consistently(self):
        r, fake = ask("How many BCA seats?", [[tool("check_seat_availability", {"program": "BCA"}, i="")],
                                              [submit("15 seats.", [], ["check_seat_availability"])]])
        messages = fake.sent[1]
        assistant = next(m for m in messages if m["role"] == "assistant")
        result = messages[-1]
        self.assertEqual(assistant["tool_calls"][0]["id"], "call_0")
        self.assertEqual(result["tool_call_id"], "call_0")
        self.assertEqual(r["source"], "tool: check_seat_availability")

    def test_a_retired_model_message_is_followed_to_the_suggested_model(self):
        class NotFound(Exception):
            status_code = 404
        msg = ("Error code: 404 - This model models/gemini-2.5-flash is no longer available to new users. "
               "Please update your code to use models/gemini-3.5-flash-lite for the latest features")
        r, fake = ask("q", [NotFound(msg), [submit("ok")]])
        self.assertEqual(fake.used[1], "gemini-3.5-flash-lite")

    def test_a_model_that_is_overloaded_twice_is_replaced(self):
        class Busy(Exception):
            status_code = 503
        msg = "This model is currently experiencing high demand. Spikes in demand are usually temporary."
        agent.time.sleep = lambda s: None
        r, fake = ask("q", [Busy(msg), Busy(msg), [submit("ok")]])
        self.assertEqual(r["answer"], "ok")
        self.assertEqual(fake.used[0], fake.used[1])      # one retry on the same model
        self.assertNotEqual(fake.used[1], fake.used[2])   # then the next model

    def test_gemini_style_daily_quota_message_switches_model(self):
        class Limited(Exception):
            status_code = 429
        slept = []
        agent.time.sleep = lambda s: slept.append(s)
        msg = Limited("429 Quota exceeded for metric GenerateRequestsPerDayPerProjectPerModel-FreeTier, limit: 20")
        r, fake = ask("q", [msg, [submit("ok")]])
        self.assertNotEqual(fake.used[0], fake.used[1])
        self.assertEqual(slept, [])


class WarmUp(Base):
    def _client(self, outcomes):
        """outcomes: model name -> None (works) or an exception to raise."""
        class C:
            def __init__(s):
                s.chat = s; s.completions = s; s.tried = []
            def create(s, **kw):
                s.tried.append(kw["model"])
                err = outcomes.get(kw["model"])
                if err:
                    raise err
                return NS(choices=[NS(message=NS(content="OK", tool_calls=None))])
        return C()

    def test_it_skips_busy_and_retired_models_and_uses_the_first_that_answers(self):
        class Err(Exception):
            def __init__(self, code): self.status_code = code
        first, second, third = agent.PROVIDER_MODELS["groq"][:3]
        c = self._client({first: Err(503), second: Err(404)})
        said = []
        got = agent.warm_up(c, say=said.append)
        self.assertEqual(got, third)
        self.assertEqual(agent.model_for(c), third)  # later calls use it, not the busy ones
        self.assertEqual(sum("Skipping" in s for s in said), 2)

    def test_a_fast_model_is_preferred_over_one_that_is_slow_right_now(self):
        clock = [0.0]
        real = agent.time.perf_counter
        agent.time.perf_counter = lambda: clock[0]
        first, second = agent.PROVIDER_MODELS["groq"][:2]
        try:
            class C:
                def __init__(s):
                    s.chat = s; s.completions = s
                def create(s, **kw):
                    clock[0] += 20.0 if kw["model"] == first else 1.0   # the first model takes 20 s, the second 1 s
                    return NS(choices=[NS(message=NS(content="OK", tool_calls=None))])
            c, said = C(), []
            self.assertEqual(agent.warm_up(c, say=said.append), second)
            self.assertTrue(any("slow right now" in s for s in said))
        finally:
            agent.time.perf_counter = real

    def test_when_every_model_is_slow_the_fastest_one_is_used(self):
        clock = [0.0]
        real = agent.time.perf_counter
        agent.time.perf_counter = lambda: clock[0]
        names = agent.PROVIDER_MODELS["groq"][:3]
        speed = {names[0]: 30.0, names[1]: 12.0, names[2]: 20.0}
        try:
            class C:
                def __init__(s):
                    s.chat = s; s.completions = s
                def create(s, **kw):
                    clock[0] += speed.get(kw["model"], 50.0)
                    return NS(choices=[NS(message=NS(content="OK", tool_calls=None))])
            self.assertEqual(agent.warm_up(C(), say=lambda s: None, max_models=3), names[1])
        finally:
            agent.time.perf_counter = real

    def test_a_bad_key_is_reported_not_worked_around(self):
        class Err(Exception):
            status_code = 401
        with self.assertRaises(RuntimeError) as cm:
            agent.warm_up(self._client({agent.PROVIDER_MODELS["groq"][0]: Err("invalid key")}), say=lambda s: None)
        self.assertIn("rejected", str(cm.exception))

    def test_gemini_style_invalid_key_is_recognised(self):
        class Bad(Exception):
            status_code = 400
        with self.assertRaises(RuntimeError) as cm:
            agent.warm_up(self._client({agent.PROVIDER_MODELS["groq"][0]: Bad("Please pass a valid API key")}), say=lambda s: None)
        self.assertIn("placeholder", str(cm.exception))

    def test_an_explicit_model_is_respected(self):
        old = agent.MODEL
        agent.MODEL = "my-model"
        try:
            self.assertEqual(agent.warm_up(self._client({}), say=lambda s: None), "my-model")
        finally:
            agent.MODEL = old


class Reasoning(Base):
    def tearDown(self):
        agent._PROVIDER[0] = "groq"

    def test_low_reasoning_is_requested_for_gemini_and_gpt_oss_only(self):
        agent._PROVIDER[0] = "gemini"
        self.assertEqual(agent.extra_args("gemini-3.8-flash"), {"reasoning_effort": "low"})
        agent._PROVIDER[0] = "groq"
        self.assertEqual(agent.extra_args("openai/gpt-oss-120b"), {"reasoning_effort": "low"})
        self.assertEqual(agent.extra_args("llama-3.3-70b-versatile"), {})
        agent._PROVIDER[0] = "anthropic"
        self.assertEqual(agent.extra_args("claude-sonnet-5-5"), {})

    def test_a_model_that_rejects_the_setting_is_retried_without_it(self):
        class Bad(Exception):
            status_code = 400
        seen = []
        class C(Fake):
            def create(s, **kw):
                seen.append("reasoning_effort" in kw)
                return super().create(**kw)
        c = C([Bad("Error code: 400 - Unsupported parameter: reasoning_effort"), [submit("ok")]])
        r = agent.answer_query("q", client=c, docs=DOCS)
        self.assertEqual(r["answer"], "ok")
        self.assertEqual(seen, [True, False])


class ListBodyErrors(Base):
    """Google sends its error body as a JSON list; the OpenAI library then shows only 'Error code: 400' in str(e)."""
    def make(self, code, body):
        class E(Exception):
            status_code = code
            def __init__(s):
                super().__init__(f"Error code: {code}"); s.body = body  # exactly what the library does
        return E()

    def test_the_retired_model_hint_is_found_in_the_body(self):
        agent.time.sleep = lambda s: None
        e = self.make(404, [{"error": {"message": "This model models/gemini-2.5-flash is no longer available. Please update your code to use models/gemini-3.5-flash-lite for the latest features"}}])
        r, fake = ask("q", [e, [submit("ok")]])
        self.assertEqual(fake.used[1], "gemini-3.5-flash-lite")

    def test_a_per_day_quota_in_the_body_switches_model_without_waiting(self):
        slept = []
        agent.time.sleep = lambda s: slept.append(s)
        e = self.make(429, [{"error": {"message": "Quota exceeded for metric GenerateRequestsPerDayPerProjectPerModel-FreeTier"}}])
        r, fake = ask("q", [e, [submit("ok")]])
        self.assertNotEqual(fake.used[0], fake.used[1]); self.assertEqual(slept, [])

    def test_high_demand_in_the_body_counts_as_overload(self):
        agent.time.sleep = lambda s: None
        e = self.make(503, [{"error": {"message": "This model is currently experiencing high demand."}}])
        r, fake = ask("q", [e, e, [submit("ok")]])
        self.assertNotEqual(fake.used[1], fake.used[2])

    def test_an_invalid_key_in_the_body_is_reported_clearly(self):
        e = self.make(400, [{"error": {"message": "Please pass a valid API key", "status": "INVALID_ARGUMENT"}}])
        c = WarmUp()._client({agent.PROVIDER_MODELS["groq"][0]: e})
        with self.assertRaises(RuntimeError) as cm:
            agent.warm_up(c, say=lambda s: None)
        self.assertIn("rejected", str(cm.exception))


class ThoughtSignature(Base):
    def test_gemini_3_thought_signature_is_sent_back_with_the_tool_result(self):
        sig = {"google": {"thought_signature": "abc123"}}
        call = NS(id="c1", type="function", function=NS(name="check_seat_availability", arguments=json.dumps({"program": "BCA"})),
                  extra_content=sig)
        r, fake = ask("How many BCA seats?", [[call], [submit("15 seats.", [], ["check_seat_availability"])]])
        sent_back = next(m for m in fake.sent[1] if m["role"] == "assistant")["tool_calls"][0]
        self.assertEqual(sent_back["extra_content"], sig)
        self.assertEqual(r["source"], "tool: check_seat_availability")

    def test_the_signature_is_also_found_in_model_extra(self):
        sig = {"google": {"thought_signature": "xyz"}}
        call = NS(id="c1", type="function", function=NS(name="check_seat_availability", arguments=json.dumps({"program": "BCA"})),
                  model_extra={"extra_content": sig})
        r, fake = ask("How many BCA seats?", [[call], [submit("15 seats.", [], ["check_seat_availability"])]])
        self.assertEqual(next(m for m in fake.sent[1] if m["role"] == "assistant")["tool_calls"][0]["extra_content"], sig)

    def test_providers_without_one_are_unaffected(self):
        r, fake = ask("How many BCA seats?", [[tool("check_seat_availability", {"program": "BCA"})], [submit("15 seats.", [], ["check_seat_availability"])]])
        self.assertNotIn("extra_content", next(m for m in fake.sent[1] if m["role"] == "assistant")["tool_calls"][0])


class Unavailable(Base):
    def test_message_uses_the_contact_details_from_the_document(self):
        msg = agent.unavailable_message(DOCS)
        for fact in ("1800-000-0000", "admissions@atlasskilltech.example", "1 working day", "Monday to Saturday, 9 AM to 6 PM"):
            self.assertIn(fact, msg)
        self.assertNotIn("15 minutes", msg)  # no invented response time

    def test_unavailable_outcome_gets_the_standard_reply_and_no_source(self):
        r, _ = ask("What is on the cafeteria menu this week?", [[submit("Not available.", ["support_hours.txt"], [], "not in docs", outcome="unavailable")]])
        self.assertEqual(r["source"], "none")
        self.assertIn("1800-000-0000", r["answer"])
        self.assertIn("could not find", r["answer"])

    def test_clarification_keeps_the_models_question(self):
        r, _ = ask("What is the status?", [[submit("Which application or ticket ID do you mean?", outcome="clarification")]])
        self.assertEqual(r["answer"], "Which application or ticket ID do you mean?")

    def test_a_normal_answer_is_untouched_and_a_missing_outcome_is_fine(self):
        r, _ = ask("What is the yearly tuition for BBA?", [[submit("Rs 1,20,000 per year.", ["fee_structure.txt"], outcome="answered")]])
        self.assertEqual(r["answer"], "Rs 1,20,000 per year.")
        r2, _ = ask("What is the yearly tuition for BBA?", [[submit("Rs 1,20,000 per year.", ["fee_structure.txt"])]])
        self.assertEqual(r2["answer"], "Rs 1,20,000 per year.")

    def test_without_the_support_document_the_models_text_is_kept(self):
        self.assertIsNone(agent.unavailable_message({"fee_structure.txt": "x"}))


class MinimalCitations(Base):
    def test_a_second_document_that_adds_nothing_is_dropped(self):
        ans = "No. The application fee of Rs 1,000 is non-refundable, so it cannot be returned."
        self.assertEqual(agent.minimal_docs(ans, ["application_process.txt", "refund_withdrawal_policy.txt"], DOCS),
                         ["application_process.txt"])

    def test_both_documents_are_kept_when_each_adds_facts(self):
        ans = ("The application fee is Rs 1,000 and non-refundable. Refunds are processed within 15 working days "
               "to the original payment source.")
        got = agent.minimal_docs(ans, ["application_process.txt", "refund_withdrawal_policy.txt"], DOCS)
        self.assertEqual(sorted(got), ["application_process.txt", "refund_withdrawal_policy.txt"])

    def test_policy_text_is_dropped_when_the_tool_result_already_says_it(self):
        tool_text = json.dumps(tools_stub.withdraw_application("APP1003"))  # the real result, including application_id
        self.assertEqual(agent.minimal_docs("Your application APP1003 has been withdrawn.", ["refund_withdrawal_policy.txt"], DOCS, tool_text), [])

    def test_policy_needed_with_a_tool_is_kept(self):
        tool_text = json.dumps({"days_to_classes": 20, "confirmation_fee_paid": 25000})
        ans = "Classes start in 20 days, so you get 100% of Rs 25,000 minus the Rs 5,000 processing charge: Rs 20,000."
        self.assertEqual(agent.minimal_docs(ans, ["refund_withdrawal_policy.txt"], DOCS, tool_text), ["refund_withdrawal_policy.txt"])

    def test_with_no_tool_the_best_document_is_always_kept(self):
        self.assertEqual(agent.minimal_docs("Yes.", ["fee_structure.txt", "scholarships.txt"], DOCS), ["fee_structure.txt"])

    def test_it_is_applied_in_the_final_source(self):
        r, _ = ask("Can I get my application fee back if I change my mind?", [[submit(
            "No. The application fee of Rs 1,000 is non-refundable, so it cannot be returned.",
            ["application_process.txt", "refund_withdrawal_policy.txt"])]])
        self.assertEqual(r["source"], "document: application_process.txt")


class Timing(Base):
    def test_timing_is_recorded(self):
        ask("How many BCA seats?", [[tool("check_seat_availability", {"program": "BCA"})],
                                    [submit("15 seats.", [], ["check_seat_availability"])]])
        tm = agent.LAST_TRACE["timing"]
        self.assertEqual(tm["llm_calls"], 2)
        self.assertEqual(tm["tool_calls"], 1)
        for k in ("total_s", "llm_s", "tool_s", "retrieval_s", "first_response_s", "prompt_tokens"):
            self.assertIn(k, tm)
        self.assertGreaterEqual(tm["total_s"], tm["llm_s"])

    def test_token_usage_is_summed_when_the_provider_reports_it(self):
        class WithUsage(Fake):
            def create(self, **kw):
                r = super().create(**kw)
                r.usage = NS(prompt_tokens=100, completion_tokens=7)
                return r
        fake = WithUsage([[tool("check_seat_availability", {"program": "BCA"})], [submit("ok", [], ["check_seat_availability"])]])
        agent.answer_query("How many BCA seats?", client=fake, docs=DOCS)
        self.assertEqual(agent.LAST_TRACE["timing"]["prompt_tokens"], 200)
        self.assertEqual(agent.LAST_TRACE["timing"]["completion_tokens"], 14)

    def test_ttft_stops_at_the_first_output(self):
        class Streamer:
            def __init__(self):
                self.chat = self; self.completions = self; self.closed = False
                self.chunks = [NS(choices=[NS(delta=NS(content=None, tool_calls=None))]),
                               NS(choices=[NS(delta=NS(content="Hi", tool_calls=None))]),
                               NS(choices=[NS(delta=NS(content="!", tool_calls=None))])]

            def create(self, **kw):
                assert kw["stream"] is True
                outer = self
                class S:
                    def __iter__(s): return iter(outer.chunks)
                    def close(s): outer.closed = True
                return S()
        s = Streamer()
        v = agent.measure_ttft("What is the yearly tuition for BBA?", client=s)
        self.assertIsNotNone(v)
        self.assertGreaterEqual(v, 0)
        self.assertTrue(s.closed)


class Retries(Base):
    def setUp(self):
        super().setUp()
        self._sleep, agent.time.sleep = agent.time.sleep, lambda s: None

    def tearDown(self):
        agent.time.sleep = self._sleep

    def test_rate_limit_is_retried(self):
        class Limited(Exception):
            status_code = 429
        r, _ = ask("What is the yearly tuition for BBA?", [Limited("rate limit"), [submit("Rs 1,20,000.", ["fee_structure.txt"])]])
        self.assertEqual(r["source"], "document: fee_structure.txt")

    def test_malformed_tool_call_is_retried(self):
        r, _ = ask("q", [RuntimeError("tool_use_failed: bad generation"), [submit("ok")]])
        self.assertEqual(r["answer"], "ok")

    def test_model_that_keeps_breaking_is_replaced(self):
        broken = RuntimeError("Tool call validation failed: attempted to call tool 'commentary' which was not in request.tools")
        r, fake = ask("q", [broken, broken, broken, broken, [submit("ok")]])
        self.assertEqual(r["answer"], "ok")
        self.assertEqual(fake.used[0], agent.PREFERRED_MODELS[0])
        self.assertEqual(fake.used[3], agent.PREFERRED_MODELS[0])  # still the same model after 3 retries
        self.assertEqual(fake.used[4], agent.PREFERRED_MODELS[1])  # then the next one

    def test_parsing_failed_wording_is_also_recovered(self):
        bad = RuntimeError("Error code: 400 - Parsing failed. The model generated output that could not be parsed. See 'failed_generation'")
        r, fake = ask("q", [bad, bad, bad, bad, [submit("ok")]])
        self.assertEqual(r["answer"], "ok")
        self.assertNotEqual(fake.used[0], fake.used[4])

    def test_a_malformed_call_is_retried_with_a_higher_temperature(self):
        class Spy(Fake):
            def create(self, **kw):
                self.temps = getattr(self, "temps", []) + [kw.get("temperature")]
                return super().create(**kw)
        spy = Spy([RuntimeError("Error code: 400 - Failed to parse tool call arguments as JSON"), [submit("ok")]])
        r = agent.answer_query("q", client=spy, docs=DOCS)
        self.assertEqual(r["answer"], "ok")
        self.assertEqual(spy.temps[0], 0)
        self.assertGreater(spy.temps[1], 0)

    def test_missing_model_switches_immediately(self):
        class NotFound(Exception):
            status_code = 404
        r, fake = ask("q", [NotFound("The model `x` does not exist"), [submit("ok")]])
        self.assertNotEqual(fake.used[0], fake.used[1])

    def test_a_rate_limited_question_gives_up_politely_at_the_deadline(self):
        class Limited(Exception):
            status_code = 429
        fake = Fake([Limited("rate limit")] * 10)
        r = agent.answer_query("What is the yearly tuition for BBA?", client=fake, docs=DOCS, deadline_s=0)
        self.assertEqual(r["source"], "none")
        self.assertIn("busy", r["answer"])
        self.assertEqual(set(r), {"query", "answer", "source", "confidence_or_reasoning"})

    def test_client_timeouts_are_retried(self):
        class APITimeoutError(Exception):
            pass
        r, _ = ask("q", [APITimeoutError("Request timed out."), [submit("ok")]])
        self.assertEqual(r["answer"], "ok")

    def test_a_used_up_daily_allowance_switches_model_at_once(self):
        class Limited(Exception):
            status_code = 429
        slept = []
        agent.time.sleep = lambda s: slept.append(s)
        tpd = Limited("Error code: 429 - Rate limit reached for model `x` on tokens per day (TPD): Limit 200000, Used 199702")
        r, fake = ask("q", [tpd, [submit("ok")]])
        self.assertEqual(r["answer"], "ok")
        self.assertNotEqual(fake.used[0], fake.used[1])
        self.assertEqual(slept, [])  # no pointless waiting

    def test_when_every_model_is_out_the_error_is_clear(self):
        class Limited(Exception):
            status_code = 429
        tpd = Limited("429 tokens per day (TPD) limit")
        with self.assertRaises(RuntimeError) as cm:
            ask("q", [tpd] * 20)
        self.assertIn("daily token limit", str(cm.exception))

    def test_real_errors_are_not_swallowed(self):
        class Bad(Exception):
            status_code = 401
        with self.assertRaises(Bad):
            ask("q", [Bad("invalid key")])


class ModelChoice(Base):
    def client(self, ids):
        return NS(models=NS(list=lambda: NS(data=[NS(id=i) for i in ids])))

    def test_picks_best_available(self):
        self.assertEqual(agent.model_for(self.client(["llama-3.1-8b-instant", "openai/gpt-oss-120b"])), "openai/gpt-oss-120b")
        self.assertEqual(agent.model_for(self.client(["llama-3.3-70b-versatile", "whisper-large"])), "llama-3.3-70b-versatile")

    def test_falls_back_to_any_llama(self):
        self.assertEqual(agent.model_for(self.client(["whisper-large", "llama-9-new"])), "llama-9-new")

    def test_listing_failure_keeps_default(self):
        bad = NS(models=NS(list=lambda: (_ for _ in ()).throw(RuntimeError("no"))))
        self.assertEqual(agent.model_for(bad), agent.PREFERRED_MODELS[0])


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

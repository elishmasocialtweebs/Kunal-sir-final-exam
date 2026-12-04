"""Tests for the web front end: the model is replaced by a stub, so no key or network is needed."""
import json, os, sys, threading, unittest
from urllib import request, error

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import agent, app  # noqa: E402


class AppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = app.make_server(0)  # port 0 = any free port
        cls.base = f"http://127.0.0.1:{cls.srv.server_address[1]}"
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown(); cls.srv.server_close()

    def setUp(self):
        self._orig = agent.answer_query
        agent.answer_query = lambda q, **kw: {"query": q, "answer": f"echo: {q}", "source": "document: fee_structure.txt",
                                        "confidence_or_reasoning": "stub"}

    def tearDown(self):
        agent.answer_query = self._orig

    def post(self, payload, raw=None):
        data = raw if raw is not None else json.dumps(payload).encode()
        req = request.Request(self.base + "/ask", data=data, headers={"Content-Type": "application/json"})
        try:
            with request.urlopen(req) as r:
                return r.status, json.loads(r.read())
        except error.HTTPError as e:
            return e.code, json.loads(e.read())

    def test_page_is_served(self):
        with request.urlopen(self.base + "/") as r:
            html = r.read().decode()
        self.assertIn("Atlas Admissions Helpdesk", html)

    def test_ask_returns_the_agent_result(self):
        code, body = self.post({"query": "What is the yearly tuition for BBA?"})
        self.assertEqual(code, 200)
        self.assertTrue({"query", "answer", "source", "confidence_or_reasoning"} <= set(body))
        self.assertEqual(set(body["timing"]), {"total_s", "llm_calls"})  # the page shows the latency

    def test_bad_requests_are_rejected(self):
        self.assertEqual(self.post({"query": "   "})[0], 400)
        self.assertEqual(self.post({"query": "x" * 501})[0], 400)
        self.assertEqual(self.post(None, raw=b"not json")[0], 400)

    def test_agent_failure_is_hidden_from_the_browser(self):
        def boom(q, **kw): raise RuntimeError("secret detail gsk_abc")
        agent.answer_query = boom
        code, body = self.post({"query": "hi"})
        self.assertEqual(code, 500)
        self.assertNotIn("gsk_", json.dumps(body))

    def test_unknown_path(self):
        with self.assertRaises(error.HTTPError) as cm:
            request.urlopen(self.base + "/nope")
        self.assertEqual(cm.exception.code, 404)


if __name__ == "__main__":
    unittest.main()

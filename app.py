"""Quick web front end for the helpdesk assistant. Standard library only (no extra packages).
Run:  python app.py            then open http://127.0.0.1:8000
The API key is read from the environment by agent.py on the server and is never sent to the browser."""
import argparse, json, os, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import agent

PAGE = (Path(__file__).resolve().parent / "static" / "index.html")
LOCK = threading.Lock()  # tools_stub keeps its state in memory, so answer one question at a time
MAX_BODY, MAX_QUERY = 10_000, 500
ANSWER_DEADLINE_S = float(os.environ.get("ATLAS_APP_DEADLINE", "75"))  # never leave the page waiting longer than this


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, PAGE.read_bytes(), "text/html")
        elif self.path == "/health":
            self._send(200, {"ok": True})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/ask":
            return self._send(404, {"error": "not found"})
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if n <= 0 or n > MAX_BODY:
                return self._send(400, {"error": "request too large or empty"})
            query = str(json.loads(self.rfile.read(n)).get("query", "")).strip()
        except (ValueError, AttributeError):
            return self._send(400, {"error": "send JSON like {\"query\": \"...\"}"})
        if not query or len(query) > MAX_QUERY:
            return self._send(400, {"error": f"question must be 1 to {MAX_QUERY} characters"})
        try:
            with LOCK:
                result = agent.answer_query(query, deadline_s=ANSWER_DEADLINE_S, fallback=True)
                tm = agent.LAST_TRACE.get("timing", {})  # read inside the lock: it belongs to this question
            result = {**result, "timing": {"total_s": float(tm.get("total_s", 0.0)), "llm_calls": int(tm.get("llm_calls", 0))}}
        except Exception as e:  # never leak internals or keys to the browser
            print("error while answering:", type(e).__name__, str(e)[:200])
            return self._send(500, {"error": "Sorry, the assistant could not answer right now. Please try again."})
        self._send(200, result)

    def log_message(self, fmt, *args):
        pass  # keep the terminal quiet


def make_server(port=8000):
    return ThreadingHTTPServer(("127.0.0.1", port), Handler)  # local only


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    if not agent.provider_config():
        print("No API key found: running in keyword-only mode (no language model). Set GROQ_API_KEY, GEMINI_API_KEY, ANTHROPIC_API_KEY or OPENAI_API_KEY for the full assistant.")
    else:
        print("Checking which model is available...")
        try:
            agent.warm_up(agent._client(None))
        except Exception as e:  # keep starting: questions then fall back to keyword mode
            print("Could not check the model service:", agent.describe_error(e)[:200])
    srv = make_server(args.port)
    print(f"Helpdesk running at http://127.0.0.1:{args.port}   (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")


if __name__ == "__main__":
    main()

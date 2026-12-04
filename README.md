# Smart Admissions & Fee Helpdesk Assistant (Atlas SkillTech University)

A tool-calling LLM agent that answers admissions and fee questions from the policy documents and the backend
functions in `tools_stub.py`, and returns the required JSON for every query.

## Run

```bash
pip install -r requirements.txt
export GROQ_API_KEY=...             # set in your own terminal, never in the code
python run.py --queries queries.json --out results.json
```

`queries.json` is a JSON list of question strings. `results.json` gets one object per query, in the same order:
`query`, `answer`, `source`, `confidence_or_reasoning`.

Model: chosen automatically from the models your Groq account offers (prefers `openai/gpt-oss-120b`, then Llama 3.3 70B). Optional environment variables: `ATLAS_MODEL` (another Groq model),
`LLM_BASE_URL` (any other OpenAI-compatible provider, with its key in `LLM_API_KEY`).

## Files

| File | Purpose |
|---|---|
| `run.py` | Command line and output file (as in the starter) |
| `agent.py` | The agent: prompt, tools, safety guard, source building |
| `tools_stub.py` | Mock backend (the examiner uses their own copy; nothing here depends on edits to it) |
| `docs/` | The 14 policy files |
| `qna.csv` | Practice questions with expected answers |
| `app.py`, `static/index.html` | Optional web front end |
| `eval.py` | Evaluation: source routing accuracy + LLM judge (`python eval.py`) |
| `tests/test_agent.py` | Offline tests with a scripted fake model (no API key needed) |
| `WRITEUP.md` | Architecture, hallucination and ambiguity handling, limitations |

## Front end (optional)

```bash
python app.py        # then open http://127.0.0.1:8000 (another port: python app.py --port 8765)
```

A small web page that asks the same agent. It uses only the standard library, listens on this computer only, and the API key
stays on the server side. Not needed for the exam command (`run.py`).

## Test

```bash
python -m unittest discover -s tests -v     # offline, no key needed
python eval.py                              # needs the API key; writes EVAL.md
```

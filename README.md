# Smart Admissions & Fee Helpdesk Assistant (Atlas SkillTech University)

A RAG + tool-calling agent. Policy questions are answered from retrieved excerpts of the policy documents; live questions
and actions go through the backend functions in `tools_stub.py`. Every query returns the required JSON.

## What the brief asks to submit
`run.py` (+ modules: `agent.py`, `retrieval.py`, `offline.py`), `requirements.txt`, the one-page `WRITEUP.md`, this README, and the output (`results_practice.json`).

## Run

```bash
pip install -r requirements.txt
export GROQ_API_KEY=...             # or ANTHROPIC_API_KEY / OPENAI_API_KEY / GEMINI_API_KEY; set in your own terminal, never in the code
python run.py --queries queries.json --out results.json
```

`queries.json` is a JSON list of question strings. `results.json` gets one object per query, in the same order:
`query`, `answer`, `source`, `confidence_or_reasoning`.

Provider: picked from the key that is set (Groq, Anthropic Claude, OpenAI, Google Gemini, or `LLM_API_KEY` + `LLM_BASE_URL`); `LLM_PROVIDER=gemini` (or groq, anthropic, openai) forces the choice when several keys are set. Each is used through its
OpenAI-compatible endpoint. Model: chosen automatically from the models the account offers (Groq: `openai/gpt-oss-120b`; Anthropic: `claude-sonnet-5-5`; Gemini: `gemini-2.5-flash`).
Optional environment variables: `ATLAS_MODEL` (a specific model), `LLM_BASE_URL` + `LLM_API_KEY` (another OpenAI-compatible
provider), `ATLAS_CONTEXT=full` (put all documents in the prompt instead of retrieving; only for comparison).

## Keyword-only mode (no language model, no key)

`offline.py` answers with rules and retrieval only: it looks for IDs and programme names, calls the backend functions by keyword rules,
calculates refunds from the brackets in the refund policy, and otherwise returns the best-matching sentences of the policy. It is used
automatically when no API key is set, and as a fallback when the model service fails (`run.py` and the web page do this). Force it with
`ATLAS_CONTEXT=offline`. It is less flexible than the language model, but it is instant and needs nothing.

```bash
python eval_offline.py                      # evaluates it on both question sets, no key needed
```

## How it works

```
question -> hybrid retrieval (retrieval.py) -> top excerpts + question -> LLM agent <-> tools -> submit_answer -> source check -> JSON
                                                   ^ the agent can also call search_policy with its own rewritten query
```

## Files

| File | Purpose |
|---|---|
| `run.py` | Command line and output file (as in the starter) |
| `agent.py` | The agent: prompt, tools, search tool, safety guard, source validation |
| `offline.py`, `eval_offline.py` | Keyword-only mode and its evaluation (no key) |
| `retrieval.py` | Chunking, BM25 + character n-gram ranking, rank fusion, span merging, match strength |
| `tools_stub.py` | Mock backend (the examiner uses their own copy; nothing here depends on edits to it) |
| `docs/` | The 14 policy files |
| `queries_practice.json`, `results_practice.json` | The 20 practice queries and the output of `run.py` on them (the output was produced in keyword mode; regenerate it with a key: `python run.py --queries queries_practice.json --out results_practice.json`) |
| `qna.csv`, `qna_extra.csv` | Practice questions (20) and 26 more I wrote, with expected answers (`python eval.py --csv qna_extra.csv`) |
| `retrieval_eval.csv`, `eval_retrieval.py` | Retrieval evaluation set and script (offline, no key); writes `RETRIEVAL_EVAL.md` |
| `eval.py` | End-to-end evaluation (needs the key); writes `EVAL.md` |
| `tests/` | Offline tests with a scripted fake model (no API key needed) |
| `app.py`, `static/index.html` | Optional web front end |
| `WRITEUP.md`, `WRITEUP.docx` | **The one-page write-up** (same text in Markdown and Word) the brief asks for: architecture and why, hallucination and ambiguity, evaluation, limitations |
| `DESIGN_NOTES.md` | Longer design notes behind the write-up |
| `ORAL_PREP.md` | Plain-language answers to likely oral-exam questions |

## Evaluate and test

```bash
python eval_retrieval.py                    # retrieval metrics, offline
python eval.py                              # end to end, needs the key
python eval.py --mode full                  # same, without retrieval (all documents in the prompt), for comparison
python eval.py --ttft                       # also measure true time to first token
python -m unittest discover -s tests -v     # offline tests
```

## Front end (optional)

```bash
python app.py        # then open http://127.0.0.1:8000 (another port: python app.py --port 8765)
```

A small web page that asks the same agent. Standard library only, local only, the API key stays on the server side.
Not needed for the exam command (`run.py`).

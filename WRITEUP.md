# Write-up: Smart Admissions & Fee Helpdesk Assistant

## Architecture chosen and why
A **tool-calling agent** (an open model on Groq, through its OpenAI-compatible API; the code picks the best tool-calling model the account offers) with **all 14 policy documents placed directly in the prompt**.
- The documents are only a few pages in total, so a vector database and chunk retrieval would add failure
  points (a missed chunk means a wrong answer) without any benefit. Putting everything in the prompt means the
  model always sees the whole policy.
- The six backend functions are exposed as tools. The model chooses when to call them, and can chain them, which
  is what mixed questions need (e.g. read `days_to_classes` from the application, then apply the refund bracket).
- A `calculate` tool does all arithmetic exactly (refunds, fee sums), because language models can slip on sums.
- A final `submit_answer` tool forces the structured output, so there is no free-text JSON to parse.
- A fine-tuned model was rejected: the data is small, the policies change, and a tool is the only way to get live values.

## How the `source` field is made trustworthy
The model proposes which documents and tools it used, but the code only accepts documents that exist in `docs/`
and tools that were really executed in that run. An invented file or a tool that was never called is dropped.
If nothing valid remains the source is `none`.

## Hallucination control
- The prompt allows only two sources of truth: the documents and tool results.
- If the answer is in neither (cafeteria menu, exchange programme), it must say the information is not available,
  point to the helpline from `support_hours.txt`, and the source becomes `none`.
- A tool that says "not found" is reported as is; the model must not substitute another ID.
- Partial information is answered partially and the missing piece is named (e.g. scholarship with income but no 12th percentage).

## Ambiguity
If a tool needs an ID or programme and the student did not give one, or the question is vague ("What is the status?"),
the model asks a clarifying question instead of calling a tool, and the source is `none`. It must not invent IDs.

## Safety for actions
`withdraw_application` changes data. A code-level guard (not only the prompt) blocks it unless the query contains the
application ID, asks to withdraw, and is neither hypothetical ("if I withdraw...") nor negated ("do not withdraw yet").
When blocked, the model gets a "not executed" result and answers from policy only, and the reasoning field says so.

## Evaluation
Ways to evaluate: (1) source routing accuracy against `qna.csv`; (2) answer correctness by exact match; (3) answer
correctness by an LLM judge; (4) a groundedness check that each fact appears in a document or tool result;
(5) review of the tool-call log; (6) human review of a sample.
**Tried:** (1) and (3), by `eval.py`. Results are written to `EVAL.md` when it is run (not filled in here until it has run).
Offline unit tests (`tests/`) check the code paths without a model: source building, the withdraw guard, the calculator,
tool errors, and the output shape.

## Known limitations
- Depends on the model following the prompt; the guards cover only the withdrawal and the source field.
- The withdraw guard uses keyword patterns, so unusual wording could be blocked wrongly or missed.
- When multiple documents apply, the source lists each one as `document: a.txt + document: b.txt`; the exact format
  for that case is not defined in the brief.
- Raising a ticket relies on the prompt only, not a code guard.
- Needs network access and an API key at run time; each query is several model calls. Groq's free tier has token-per-minute
  limits, so calls are retried with a wait when rate limited, which can make a run slower.
- An open model such as Llama follows tool-call instructions less reliably than the largest models; the code retries malformed
  tool calls and the guards limit the damage, but the answers should be reviewed.
- Fees and policy are read from the documents; no handling of conflicting documents.

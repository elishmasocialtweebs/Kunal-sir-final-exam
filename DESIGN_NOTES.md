# Extended design notes (the one-page write-up is `WRITEUP.md`)

## Architecture: RAG + a tool-calling agent
```
question -> hybrid retrieval -> top excerpts -> LLM agent <-> backend tools / calculator / search_policy -> submit_answer -> source check -> JSON
```
- **RAG for policy.** The 14 documents are indexed. For each question the system retrieves the most relevant excerpts and gives
  only those to the model, each headed by its file name. The model can call `search_policy` with its own rewritten query if the first
  excerpts do not answer the question (agentic retrieval).
- **Tools for live data and actions.** The six backend functions are tools; the model picks them and can chain them. Mixed questions
  need this (read `days_to_classes` from the application, then apply the refund bracket from the retrieved policy).
- **Exact arithmetic.** A `calculate` tool does every sum and percentage, because language models can slip on arithmetic.
- **Structured output.** A final `submit_answer` tool forces the answer, sources and reasoning into fields; no free-text JSON is parsed.
- **Fine-tuning rejected:** the data is tiny, policies change, and live values can only come from tools.

## Keyword-only fallback
`offline.py` is a rule-based assistant that needs no language model. It is used when there is no API key and as a fallback when the model
service fails, so the program still returns a grounded answer instead of an error. Keyword rules pick a backend function (or ask for a
missing ID or programme), the refund is calculated from the brackets parsed out of the refund policy plus the application's own days to
classes and fee paid, and policy questions get the best-matching sentences from the same retrieval. A withdrawal only happens for a clear
command with an ID, never for a question or hypothetical. It answers in well under a millisecond per question.
It is weaker than the language model: it cannot do reasoning that goes beyond the text (for example, work out which scholarship band 85% falls in).
`eval_offline.py` runs both question sets through it with no key: source routing 20/20 (practice) and 26/26 (extra), key facts present in
17/20 and 24/26, abstention 7/7, no unsafe action. Those sets were also used while building it, so they are optimistic.

## Retrieval strategy
1. **Chunking:** each document is cut into small overlapping windows of 3 lines (stride 2). Each chunk is indexed with its document
   name and title, so "refund" finds the bullet lines of the refund policy even where they do not repeat the word.
2. **Two rankers:** BM25 on stemmed words (exact vocabulary, numbers, rare terms) and TF-IDF cosine on character 3/4-grams
   (typos and spelling variants such as instalment/installment).
3. **Query expansion:** a small hand-written domain thesaurus (cancel -> withdraw, dorm -> hostel, cost -> fee) at lower weight.
4. **Fusion:** Reciprocal Rank Fusion of the two rankers; rank based, so the two score scales need no calibration.
5. **Context building:** top 4 chunks are merged into contiguous spans per document, so the model sees coherent text.
6. **Match strength:** the share of the question's rare words found in the retrieved text; "weak" warns the model the policy may
   not contain the answer.
- **Why not embeddings:** Groq has no embedding endpoint, the corpus is 14 short files, and a lexical hybrid is free, offline,
  deterministic and easy to explain. The cost: no true semantic matching beyond n-grams and the thesaurus.

## Why this design (and what would prove it)
| Alternative | Why not |
|---|---|
| All documents in the prompt, no retrieval | Works at 14 files, but every question pays for the whole policy set (about 5.5x the tokens here), which costs latency, and it stops working as documents grow. It is kept as `ATLAS_CONTEXT=full` for comparison. |
| RAG only, no tools | Cannot answer live questions (application status, seats, tickets) or take actions. |
| Tools only, no retrieval | Policy answers would come from model memory, which is exactly what the exam calls hallucination. |
| Fine-tuned model | Cannot know live values, goes stale when policy changes, and cannot show where an answer came from. |
This design fits the three kinds of question in the brief (policy, live data, both) and keeps every answer traceable to a document or a tool.
It is justified, not proven "best": the experiment that settles it is `python eval.py` against `python eval.py --mode full`, comparing
correctness, groundedness, latency and tokens.

## Latency and time to first token (TTFT) in an agentic system
- **Latency** is the time to the final answer. In an agent it is a sum: retrieval + every model call + every tool call + retries and waits on
  rate limits. Each extra step is another network round trip, so latency grows with the number of steps.
- **TTFT** is the time until the first output token arrives; it matters for streamed chat. In an agent, tool-call steps produce no text the
  user can read, so the user-visible TTFT is roughly the whole latency unless the final answer is streamed. Here the final answer is
  produced through a `submit_answer` tool call and is not streamed, so I report both measures separately: end-to-end latency, and a
  true TTFT of the first (streamed) model call, measured by `python eval.py --ttft` (one extra call per question).
- **What keeps latency down:** the first retrieval runs before the model call (about 1 ms), so a pure policy question needs one model call
  instead of two or more; the prompt carries only about 18% of the policy text, so fewer tokens to read; the calculator and tools run
  in-process.
- **What I did not do:** stream the final answer, cache answers, run tool calls in parallel, or route easy questions to a smaller model.
- `eval.py` reports mean, p50 and p95 latency, the split between retrieval, model calls and tools, model and tool calls per question, and
  tokens. The web page shows the time and model calls under each answer. No real-model numbers are recorded here yet.

## Hallucination, ambiguity, safety
- Only two sources of truth: retrieved excerpts and tool results. If neither has the answer, the model says so, points to the helpline,
  and the source is `none`. A weak match triggers one more search before it gives up.
- **The `source` field is validated in code:** a document counts only if its text was actually shown to the model in this run (retrieved
  or found by `search_policy`), and a tool counts only if it was really executed. Invented citations are dropped.
- **Minimal citations:** after the model answers, code keeps only the documents that add facts the tool results and the other
  documents do not already cover, so a second file that merely repeats the same fact is not listed (exact-match source scoring).
- Missing ID or vague question: the model asks a clarifying question instead of calling a tool or inventing an ID (source `none`).
- `withdraw_application` changes data, so a code guard blocks it unless the query contains the ID, asks to withdraw, and is not
  hypothetical ("if I withdraw...") or negated ("do not withdraw yet").

## Evaluation and metrics
**Ways to evaluate:** retrieval metrics; answer correctness (exact match or LLM judge); groundedness/faithfulness; routing accuracy;
abstention on unanswerable questions; action safety; comparison against a no-retrieval baseline; latency, TTFT, steps and tokens; human review.

**Retrieval (offline, `eval_retrieval.py`, 55 developer-written questions: 49 answerable with a known gold document, 6 unanswerable)**

| Metric | What it measures |
|---|---|
| Hit@k | a gold document is among the top k documents |
| MRR@5 | 1 / rank of the first gold document, averaged |
| nDCG@5 | quality of the whole ranking (1.0 = perfect order) |
| Recall@4 | share of gold documents found in the 4 chunks the agent receives |
| Precision@4 | share of those 4 chunks that come from a gold document |
| Context size | characters sent to the model vs all documents |
| Abstention | unanswerable questions flagged "weak" / answerable ones wrongly flagged |

Results (hybrid, the method used): Hit@1 0.92, Hit@3 1.00, MRR@5 0.95, nDCG@5 0.96, Recall@4 0.99, Precision@4 0.39 (a gold document
rarely fills all 4 chunks, so the ceiling is below 1). On the 9 hard questions (typos, different wording) Hit@4 is 1.00 for the hybrid
and the n-gram ranker but 0.89 for BM25 alone, which is where the hybrid helps. Retrieved context is 18% of the size of all documents.
The weak-match flag caught 6/6 unanswerable questions and wrongly flagged 5/49 answerable ones.
Full tables, including the BM25-only, n-gram-only and document-prior ablations, are in `RETRIEVAL_EVAL.md`.

**End to end (`eval.py`, 20 practice questions):** source routing accuracy, retrieval hit, answer correctness and groundedness (both LLM
judges), abstention on trick and ambiguous questions, and unsafe actions (must be 0), plus latency and cost (see above); `--mode full` runs the same without retrieval for
comparison. Already measured, because it does not need the model: the expected document was retrieved for 12 of 12 practice questions that need one. **Tried:** the retrieval evaluation above. The end-to-end numbers are not filled in here until `eval.py` has been run
with the API key.

**Second question set:** `qna_extra.csv` has 26 more questions (12 document, 7 tool, 3 mixed, 2 trick, 2 ambiguous) written from the
documents and the mock backend, to test beyond the 20 practice questions. I wrote them, so they are not an independent test.

**Robustness:** a malformed tool call from the model is retried at a higher temperature (a retry at temperature 0 would repeat the same
broken output), then the next available model is tried. In the first real run, 6 of 20 questions failed this way before the fix.

## Known limitations
- The retrieval question set was written by me, and I added thesaurus words after seeing misses, so the retrieval numbers are
  optimistic for unseen questions. The abstention threshold (0.5) was chosen on only 6 unanswerable questions.
- The thesaurus is hand-written and small; wording it does not cover relies on the n-gram ranker and the model's own `search_policy` queries.
- Differences between the ranking methods are small on this tiny corpus (most are near the ceiling), so the hybrid's advantage is
  shown mainly on the hard questions, which are only 9.
- Depends on the model following the prompt; the code guards cover the withdrawal and the source field only.
- The withdraw guard uses keyword patterns, so unusual wording could be blocked wrongly or missed. Raising a ticket relies on the prompt only.
- Groq's free tier has token-per-minute limits, so calls are retried with a wait and a run can be slow. An open model follows tool
  instructions less reliably than the largest models; malformed tool calls are retried and a failing model is replaced.
- When several documents apply, the source lists each as `document: a.txt + document: b.txt`; the brief does not define that case.

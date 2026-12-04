# Write-up: Smart Admissions & Fee Helpdesk Assistant (Atlas SkillTech University)

## Architecture chosen and why
`question -> hybrid retrieval over the 14 documents -> LLM agent (6 backend functions + calculator + search tool) -> validated JSON`
- **RAG for policy.** Documents are cut into 3-line chunks and indexed in memory. Chunks are ranked by BM25 and by character n-grams (typos, word forms), fused with Reciprocal Rank Fusion; the top 4 chunks (about 19% of the text) go to the model. I chose lexical retrieval, not embeddings: the corpus is 14 short files, it is free, offline and deterministic, and it can be measured exactly.
- **Tool calling for live data and actions.** The model picks the backend function and can chain calls: a mixed question reads `days_to_classes` from the application, then applies the refund bracket from the retrieved policy. A calculator tool does the arithmetic exactly.
- **Rejected:** all documents in the prompt (about 5x the tokens, does not scale), RAG only (no live data), fine-tuning (no live values, goes stale).
- **Fallback:** a rule-based keyword mode (`offline.py`) answers when there is no key or the model service fails.

## Hallucination and ambiguity
- Only retrieved excerpts and tool results count as facts. If neither has the answer, the reply is the standard "not available" message with the helpline and email read from `support_hours.txt`, and `source` is `none`. A weak-match flag triggers one more search first.
- **`source` is validated in code:** a document counts only if its text was shown to the model, a tool only if it really ran, and a document that adds nothing is dropped.
- A missing ID or programme, or a vague question ("What is the status?"), gets a clarifying question; IDs are never invented.
- Withdrawal changes data, so a code guard allows it only for a clear command with the ID, never for a hypothetical or "do not withdraw".

## Evaluation
**Ways:** retrieval metrics (Hit@k, MRR, nDCG, recall, precision), answer correctness and groundedness (model as judge), source-routing accuracy, abstention on unanswerable questions, unsafe actions, latency, TTFT and tokens, and a no-retrieval baseline (`eval.py --mode full`). **Tried:**
- **Retrieval** (`eval_retrieval.py`, 55 questions I wrote): Hit@3 1.00, MRR@5 0.96, nDCG@5 0.97; on typo and reworded questions Hit@4 is 1.00 for the hybrid against 0.89 for BM25 alone; 6 of 6 unanswerable questions flagged weak, 5 of 49 answerable ones wrongly.
- **Keyword mode** (`eval_offline.py`, 46 questions): right source 20/20 and 26/26, abstention 7/7, 0 unsafe actions.
- **End to end with the model** (`eval.py`, results in `EVAL.md`): first run, policy questions 9/10 right, mean latency 5.2 s per question; tool questions failed on a Gemini 3 requirement (thought signatures), now fixed. Final numbers: [fill in after the last run].

## Known limitations
- My retrieval questions were written by me and I added thesaurus words after seeing misses, so the retrieval numbers are optimistic; the abstention threshold rests on 6 examples.
- Lexical retrieval has no true semantic matching; the model-based search tool and the thesaurus cover part of that.
- Open and new models sometimes produce malformed tool calls; I retry, raise the temperature, and switch model, but cannot rule it out.
- The keyword mode is rule based and brittle for unusual wording; the withdraw guard is keyword based.
- Latency: the answer is not streamed; each model call takes about 5 s on a free tier and tool questions need two or more.
- Exact-match source scoring can penalise a correct answer that cites an extra valid document.

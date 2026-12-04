# Smart Admissions & Fee Helpdesk Assistant (Atlas SkillTech University): Write-up

## Architecture chosen and why
Pipeline: question → hybrid retrieval over the 14 documents → LLM agent (6 backend functions, calculator, search tool) → validated JSON.
- **RAG for policy.** Documents are cut into 3-line chunks and indexed in memory. BM25 and character n-grams (typos, word forms) rank the chunks, Reciprocal Rank Fusion merges the two rankings, and the top 4 chunks (about 19% of the text) go to the model. I chose lexical retrieval over embeddings because the corpus is 14 short files, and it is free, deterministic and exactly measurable.
- **Tool calling for live data and actions.** The model picks the backend function and can chain calls: a mixed question reads `days_to_classes`, then applies the refund bracket from the policy. A calculator tool does exact arithmetic.
- **Rejected:** all documents in the prompt (about 5x the tokens, does not scale), RAG only (no live data), fine-tuning (no live values, goes stale).
- **Latency:** retrieval runs before the model call (about 1 ms), so a policy question needs one model call; the prompt stays small, models are asked to think less, a start-up probe picks a fast working model, and a time limit gives a polite "busy" reply instead of waiting.
- **Fallback:** a rule-based keyword mode (`offline.py`) answers when there is no key or the model service fails.

## Hallucination and ambiguity
- Only retrieved excerpts and tool results count as facts. Otherwise the reply is the standard "not available" message with the helpline and email from `support_hours.txt`, and `source` is `none`. A weak-match flag makes the model search once more before giving up.
- The `source` field is validated in code: a document counts only if the model was shown its text, a tool only if it really ran, and a document that adds nothing is dropped.
- A missing ID or programme, or a vague question, gets a clarifying question; IDs are never invented.
- Withdrawal is guarded in code: only a clear command with an ID, never a hypothetical or "do not withdraw".

## Evaluation
**Ways:** retrieval metrics, answer correctness and groundedness (model as judge), source-routing accuracy, abstention, unsafe actions, latency and TTFT, and a no-retrieval baseline (`eval.py --mode full`). **Tried:**
- **Retrieval** (55 questions I wrote): Hit@3 1.00, MRR@5 0.96, nDCG@5 0.97; on typo and reworded questions Hit@4 is 1.00, against 0.89 for BM25 alone; the weak-match flag caught 6 of 6 unanswerable questions (5 of 49 false alarms).
- **Keyword mode** (46 questions): right source 20/20 and 26/26, abstention 7/7, 0 unsafe actions.
- **End to end with the model** (`eval.py`): first run, policy questions 9/10, mean latency 5.2 s per question; tool questions failed on a Gemini 3 requirement, now fixed. Final numbers: [fill in after the last run].

## Known limitations
- My test questions were written by me and the thesaurus was tuned after misses, so the retrieval numbers are optimistic.
- Lexical retrieval has no true semantic matching.
- Models sometimes make malformed tool calls; I retry and switch model but cannot rule it out.
- The keyword mode and the withdraw guard are keyword based and brittle for unusual wording.
- The answer is not streamed: a model call takes about 5 s, and tool questions need two or more.
- Exact-match source scoring can penalise a correct answer that cites an extra valid document.

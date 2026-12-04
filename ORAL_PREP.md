# Oral exam preparation (plain language)

Read this, then explain each answer in your own words. Do not memorise it; the examiner can tell.

## The system in one minute
A student asks a question. The system first **searches the policy documents** and takes the few most relevant passages (that is the RAG part).
Those passages and the question go to a language model. The model can also **call functions** (look up an application, check seats, withdraw,
raise a ticket, a calculator, or search the documents again). It then returns the answer, where the answer came from, and a short reason.
Before the result is saved, my code checks the sources and blocks risky actions.

## Questions you may get

**1. What is RAG and why did you use it?**
Retrieval-Augmented Generation: instead of relying on the model's memory, you retrieve relevant text first and make the model answer from it.
It keeps answers tied to the documents, so they can be checked, and it avoids sending every document with every question.

**2. How does your retrieval work?**
Documents are cut into small overlapping chunks of 3 lines, each stored with its file name and title. A question is scored against the chunks
in two ways: **BM25** (matches the same words, weighting rare words more) and **character n-grams** (matches pieces of words, so typos and
spelling variants like instalment/installment still match). The two rankings are combined with **Reciprocal Rank Fusion**: each chunk gets
1/(k + rank) from each list, and the scores are added. The top 4 chunks are merged into readable passages.

**3. Why two rankers?**
BM25 is precise on exact words and numbers; n-grams survive typos and word forms. The hybrid is more robust. On my hard questions (typos,
different wording) BM25 alone got 0.89 and the hybrid 1.00, though that is only 9 questions.

**4. Why not embeddings?**
Groq has no embedding endpoint, the corpus is only 14 short files, and a lexical hybrid is free, offline, deterministic and easy to explain.
The cost is that it cannot match true meaning beyond word pieces and my small thesaurus. With more documents I would add embeddings.

**5. What is the thesaurus?**
A small hand-written list that adds the policy's own words to a question (cancel -> withdraw, dorm -> hostel, cost -> fee). Its weakness: I
added entries after seeing misses on my own test set, so the retrieval scores are optimistic.

**6. What is an agent / tool calling?**
The model is given a list of functions with descriptions. Instead of answering, it can reply "call this function with these arguments". My code
runs the function, gives the result back, and the model continues. It can chain several calls (look up the application, then calculate).

**7. Why do you also have a `search_policy` tool?**
The first search uses the student's wording. If the passages do not contain the answer, the model can search again with better wording.

**8. How do you stop hallucination?**
(1) The model may only use the retrieved passages and tool results. (2) If neither has the answer, it must say so and set the source to none.
(3) A weak-match signal tells it when the search found little. (4) My code validates the `source` field: a document counts only if its text
was actually shown to the model, and a tool counts only if it really ran. (5) A minimal-citation rule drops documents that add nothing.

**9. How do you handle ambiguous questions?**
If an ID or programme is missing, or the question is vague ("What is the status?"), the model asks a clarifying question instead of calling a
tool or inventing an ID. The source is none.

**10. Why is there a code guard on withdrawal?**
Withdrawing changes data and cannot be undone. The prompt asks the model to be careful, but a prompt is not a guarantee. The code blocks the call
unless the question contains the application ID, asks to withdraw, and is not hypothetical ("if I withdraw") or negated ("do not withdraw yet").

**11. Why a calculator tool?**
Language models can make arithmetic slips. Refund amounts must be exact, so the model calls a safe calculator.

**12. How did you evaluate it? What are the metrics?**
- Retrieval: **Hit@k** (a right document is in the top k), **MRR** (1 divided by the rank of the first right document, averaged),
  **nDCG** (quality of the whole ordering), **Recall@4** and **Precision@4** (of the 4 chunks the model gets), context size, and how often the weak-match flag is right.
- End to end: **source routing accuracy**, **answer correctness** and **groundedness** (both judged by a model), abstention on trick and
  ambiguous questions, unsafe actions (must be 0), plus latency, steps and tokens.
- Baseline: the same questions with all documents in the prompt (`--mode full`) to see whether retrieval helps or hurts.

**13. What is groundedness?**
Whether every claim in the answer is supported by the retrieved text or the tool results. It checks for made-up facts even when the answer sounds right.

**14. What are latency and TTFT?**
Latency is the time to the final answer. TTFT is the time to the first token. In an agent, each tool step is another round trip, so latency
adds up. My final answer is not streamed, so the user waits for all of it. I measure both: total latency, and TTFT of the first streamed call.

**15. Why retry a failed tool call at a higher temperature?**
The model sometimes produces a malformed tool call. At temperature 0 the same request gives the same broken output, so retrying changes
nothing. A little randomness lets it produce a valid call. If a model keeps failing, the code switches to another available model.

**15b. What happens if the model service is down or you have no key?**
The program falls back to a keyword-only mode (`offline.py`): rules pick the backend function, the refund is calculated from the policy
brackets, and policy questions get the best-matching sentences. It is instant and always grounded, but less flexible than the language model.

**16. What are the limitations?**
My test questions were written by me, so the numbers are optimistic. The thesaurus is small and hand-made. Groq's free tier is slow and rate
limited. An open model follows tool instructions less reliably. The withdraw guard uses keyword patterns. Exact-match scoring penalises a
correct answer that cites a different but valid document.

**17. What would you do with more time?**
Add embeddings and a reranker; stream the final answer; cache repeated questions; run independent tool calls in parallel; build a larger
held-out question set written by someone else.


## Data, storage and latency (very likely questions)

**A. Where is the database stored? What did you use?**
There is no database server. The 14 policy documents are plain `.txt` files in the `docs/` folder. At start-up the program reads them,
cuts them into 23 small chunks and builds the search index in memory (Python dictionaries); this takes milliseconds, so nothing is saved
to disk. The mock backend (`tools_stub.py`) also lives in memory and resets on every run. So there is no vector database and no embeddings:
the "vectors" are sparse word-weight vectors (BM25 and character n-grams). For a bigger corpus I would use Postgres with pgvector, or Chroma or
FAISS with embeddings; with 14 short files that would add complexity and failure points for no gain.

**B. What is latency, and how did you handle it?**
Latency is the time from the question to the final answer. In an agent it is a sum: retrieval + every model call + every tool call + any
retries or waiting on rate limits. What I did:
1. Retrieval runs before the model call and takes about 1 ms, so a policy question needs only one model call (no extra "search" round trip).
2. Only the relevant excerpts go in the prompt (about 19% of the policy text, about 2,100 tokens), so the model reads less.
3. The calculator and the backend tools run in the same process (under a millisecond).
4. Models are asked to think less (low reasoning effort), which shortens each call.
5. At start-up a tiny test message is sent to each candidate model; busy, retired or over-quota models are skipped and the fastest working one is used.
6. A time limit per question (75 s on the web page) returns a polite "busy" message instead of waiting forever; the page shows elapsed seconds.
7. Retries with waiting for rate limits, a higher temperature for a malformed tool call, and an automatic switch to another model when one is busy or out of quota.
8. If the model service fails or there is no key, the keyword-only mode answers in about 0.2 ms.
Measured with `eval.py`: mean, p50 and p95 latency, the split between retrieval, model calls and tools, steps and tokens per question.
My real run with `gemini-3.5-flash-lite`: mean 5.2 s per question, p95 7.6 s, one model call for policy questions.
Not done: streaming the answer, caching, running tool calls in parallel, routing easy questions to a smaller model.

**C. What is TTFT, and is it part of latency?**
TTFT is Time To First Token: how long after sending the request the first generated token arrives. Yes, it is part of latency, the first part:
latency is roughly TTFT + (number of output tokens x time per token), and TTFT itself is mostly network time plus the model reading the prompt.
It matters for streamed chat, because the user sees text starting at TTFT even though the full answer takes longer. In an agent it is less
helpful on its own: tool-call steps produce no text the user can read, so the user-visible TTFT is close to the whole latency unless the final
answer is streamed. My final answer is produced through a `submit_answer` tool call and is not streamed, so I report two numbers:
end-to-end latency, and (with `python eval.py --ttft`) the true TTFT of the first streamed model call.

**D. How would you reduce latency further?**
Stream the final answer so the user sees text at TTFT; cache repeated questions; run independent tool calls in parallel; use a smaller or faster
model for easy questions; shorten the prompt and the tool descriptions; keep a warm connection to the provider.

## Numbers worth remembering
- 14 documents, 23 chunks of up to 3 lines; top 4 chunks per search (about 18% of the policy text).
- Retrieval on my 55 questions: Hit@3 = 1.00, MRR = 0.95; the expected document was retrieved for 12 of 12 practice questions that need one.
- Practice set: 20 questions (10 document, 5 tool, 2 mixed, 2 trick, 1 ambiguous). Extra set: 26 questions I wrote (`qna_extra.csv`).
- Old (pre-RAG) end-to-end run: 12/20, with 6 of the 8 misses caused by malformed tool calls that I have since fixed.

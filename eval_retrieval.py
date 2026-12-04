"""Evaluate the RETRIEVAL step on its own (offline: no API key, no network, deterministic).

Ground truth: retrieval_eval.csv lists, for each question, the document(s) that contain the answer (gold_docs).
Questions with no gold document are 'unanswerable' and are used to test the weak-match (abstention) signal.

Metrics (computed over the ranked list of chunks, at document level):
  Hit@k        share of questions where a gold document is among the top k documents
  MRR@5        mean of 1 / rank of the first gold chunk (0 if not in the top 5)
  nDCG@5       ranking quality over documents with binary relevance (1.0 = perfect order)
  Recall@4     share of the gold documents found among the top 4 chunks (4 is the k the agent uses)
  Precision@4  context precision: share of the 4 retrieved chunks that come from a gold document
  Context size average characters sent to the model vs all 14 documents (how much smaller the prompt is)
  Abstention   weak-match flag: caught = unanswerable questions flagged weak; false alarms = answerable ones flagged weak

Run: python eval_retrieval.py   (writes RETRIEVAL_EVAL.md)"""
import csv, math, sys

import agent, retrieval

K_AGENT = agent.TOP_K
METHODS = [("bm25", "BM25 only"), ("ngram", "char n-gram only"), ("hybrid", "hybrid (BM25 + n-gram, RRF)"),
           ("hybrid_doc", "hybrid + document prior")]


def load(path="retrieval_eval.csv"):
    rows = []
    for r in csv.DictReader(open(path, encoding="utf-8")):
        gold = {g.strip() for g in r["gold_docs"].split(";") if g.strip()}
        rows.append({"q": r["query"], "gold": gold, "kind": r["kind"]})
    return rows


def ranked_docs(index, query, method):
    """Documents in rank order (a document appears once, at the position of its best chunk)."""
    seen = []
    for c, _ in index.rank(query, method):
        if c.doc not in seen:
            seen.append(c.doc)
    return seen


def metrics(index, rows, method):
    answerable = [r for r in rows if r["gold"]]
    hit = {1: 0, 3: 0, 5: 0}
    mrr = ndcg = rec = prec = 0.0
    misses = []
    for r in answerable:
        ranked = ranked_docs(index, r["q"], method)[:5]
        rel = [1 if d in r["gold"] else 0 for d in ranked]
        for k in hit:
            hit[k] += any(rel[:k])
        first = next((i for i, x in enumerate(rel) if x), None)
        mrr += 1 / (first + 1) if first is not None else 0
        dcg = sum(x / math.log2(i + 2) for i, x in enumerate(rel))
        ideal = sum(1 / math.log2(i + 2) for i in range(min(len(r["gold"]), 5)))
        ndcg += dcg / ideal if ideal else 0
        chunks4 = [c.doc for c, _ in index.rank(r["q"], method)][:K_AGENT]  # what the agent actually receives
        rec += len(r["gold"] & set(chunks4)) / len(r["gold"])
        prec += sum(d in r["gold"] for d in chunks4) / K_AGENT
        if not r["gold"] & set(chunks4):
            misses.append((r["q"], sorted(r["gold"]), chunks4))
    n = len(answerable)
    return {"n": n, "hit1": hit[1] / n, "hit3": hit[3] / n, "hit5": hit[5] / n, "mrr": mrr / n, "ndcg": ndcg / n,
            "recall4": rec / n, "prec4": prec / n, "misses": misses}


def main():
    docs = agent.load_docs()
    index = retrieval.Index(docs)
    rows = load()
    total_chars = sum(len(t) for t in docs.values())
    n_ans = sum(1 for r in rows if r["gold"])
    out = [f"# Retrieval evaluation", "",
           f"{len(rows)} questions: {n_ans} answerable (gold document known), {len(rows) - n_ans} unanswerable. "
           f"{len(index.chunks)} chunks from {len(docs)} documents. The questions were written by the developer, "
           "so the numbers show how well this design works on this question set, not on the hidden exam set.", "",
           "| Method | Hit@1 | Hit@3 | Hit@5 | MRR@5 | nDCG@5 | Recall@4 | Precision@4 |", "|---|---|---|---|---|---|---|---|"]
    results = {}
    for m, name in METHODS:
        x = metrics(index, rows, m)
        results[m] = x
        out.append(f"| {name} | {x['hit1']:.2f} | {x['hit3']:.2f} | {x['hit5']:.2f} | {x['mrr']:.2f} | {x['ndcg']:.2f} | {x['recall4']:.2f} | {x['prec4']:.2f} |")

    hard = [r for r in rows if r["kind"] == "hard"]
    out += ["", f"### Hard questions only (typos, different wording): {len(hard)}", "", "| Method | Hit@4 |", "|---|---|"]
    for m, name in METHODS:
        h = sum(any(c.doc in r["gold"] for c, _ in index.rank(r["q"], m)[:K_AGENT]) for r in hard) / len(hard)
        out.append(f"| {name} | {h:.2f} |")

    sizes = [sum(len(r_["text"]) for r_ in index.search(r["q"], K_AGENT)["results"]) for r in rows]
    out += ["", "### Context size", "",
            f"Average retrieved context: {sum(sizes) / len(sizes):.0f} characters, against {total_chars} characters for all documents "
            f"({100 * sum(sizes) / len(sizes) / total_chars:.0f}% of the full policy set)."]

    unans = [r for r in rows if not r["gold"]]
    flagged = lambda r: index.search(r["q"], K_AGENT)["match"] == "weak"
    caught = [r for r in unans if flagged(r)]
    false_alarm = [r for r in rows if r["gold"] and flagged(r)]
    out += ["", "### Abstention signal (weak match)", "",
            f"- Unanswerable questions flagged weak: {len(caught)}/{len(unans)}",
            f"- Answerable questions wrongly flagged weak: {len(false_alarm)}/{n_ans}"]
    out += [f"  - not caught: {r['q']}" for r in unans if r not in caught]
    out += [f"  - false alarm: {r['q']}" for r in false_alarm]

    miss = results["hybrid"]["misses"]
    out += ["", f"### Retrieval misses for the hybrid method at k={K_AGENT}: {len(miss)}", ""]
    for q, gold, got in miss:
        out.append(f"- {q}  \n  gold: {gold}  \n  got: {got}")
    open("RETRIEVAL_EVAL.md", "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()

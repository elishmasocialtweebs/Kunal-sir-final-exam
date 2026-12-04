"""Evaluate the assistant on the practice set (qna.csv).

Two measures (needs GROQ_API_KEY):
  1. Source routing accuracy: did the system pick the right sources (document / tool / both / none)?
  2. Answer correctness by an LLM judge: does the answer contain the same key facts and numbers as the expected one?
Also reports the hallucination-control result: for 'trick' and 'ambiguous' questions, did it answer 'none'?

Run:  python eval.py            (writes eval_results.json and EVAL.md)
      python eval.py --no-judge (routing accuracy only)"""
import argparse, csv, json, re
from collections import defaultdict

import agent


def sources(s):
    return frozenset(p.strip() for p in str(s).split("+") if p.strip())


def judge(client, row, got):
    prompt = (
        "You grade an admissions helpdesk answer against a reference answer.\n"
        f"Question: {row['query']}\nReference answer: {row['expected_answer']}\nSystem answer: {got['answer']}\n\n"
        "Correct = every key fact and number in the reference is present and nothing in the system answer contradicts it "
        "(extra harmless detail is fine, wording does not matter). For questions the reference says cannot be answered or are "
        "ambiguous, the system answer is correct only if it says the information is unavailable or asks a clarifying question.\n"
        'Reply with only JSON: {"correct": true or false, "reason": "short"}')
    resp = agent.chat(client, model=agent.model_for(client), temperature=0, max_tokens=300, messages=[{"role": "user", "content": prompt}])
    text = resp.choices[0].message.content or ""
    m = re.search(r"\{.*\}", text, re.S)
    try:
        return json.loads(m.group(0))
    except Exception:
        return {"correct": False, "reason": f"judge reply not parseable: {text[:80]}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="qna.csv")
    ap.add_argument("--no-judge", action="store_true")
    args = ap.parse_args()
    rows = list(csv.DictReader(open(args.csv, encoding="utf-8")))
    client = agent.make_client()
    results, by_type = [], defaultdict(lambda: {"n": 0, "route": 0, "judge": 0})
    for row in rows:
        try:
            got = agent.answer_query(row["query"], client=client)
        except Exception as ex:  # a failed question counts as a miss; the run carries on
            got = {"answer": f"ERROR: {type(ex).__name__}: {str(ex)[:150]}", "source": "error", "confidence_or_reasoning": ""}
        route_ok = sources(got["source"]) == sources(row["source"])
        verdict = {"correct": None, "reason": "judge skipped"} if args.no_judge else judge(client, row, got)
        t = by_type[row["type"]]
        t["n"] += 1; t["route"] += route_ok; t["judge"] += bool(verdict["correct"])
        results.append({"type": row["type"], "query": row["query"], "expected_source": row["source"], "got_source": got["source"],
                        "route_ok": route_ok, "judge_correct": verdict["correct"], "judge_reason": verdict["reason"],
                        "expected_answer": row["expected_answer"], "got_answer": got["answer"]})
        print(f"[{'OK ' if route_ok else 'BAD'}] {row['type']:9} {row['query'][:70]}")
    json.dump(results, open("eval_results.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    n = len(results)
    route = sum(r["route_ok"] for r in results)
    lines = ["# Evaluation (practice set)", "", f"Model: {agent.model_for(client)}", "",
             f"- Source routing accuracy: {route}/{n} ({100 * route / n:.0f}%)"]
    if not args.no_judge:
        j = sum(bool(r["judge_correct"]) for r in results)
        lines.append(f"- Answer correctness (LLM judge): {j}/{n} ({100 * j / n:.0f}%)")
    lines += ["", "| Type | Questions | Routing correct | Judge correct |", "|---|---|---|---|"]
    for k, v in by_type.items():
        lines.append(f"| {k} | {v['n']} | {v['route']} | {'-' if args.no_judge else v['judge']} |")
    bad = [r for r in results if not r["route_ok"] or r["judge_correct"] is False]
    if bad:
        lines += ["", "## Misses", ""]
        for r in bad:
            lines.append(f"- **{r['query']}**\n  - expected `{r['expected_source']}`, got `{r['got_source']}`\n  - judge: {r['judge_reason']}")
    open("EVAL.md", "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

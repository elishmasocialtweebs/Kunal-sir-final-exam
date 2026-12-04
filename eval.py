"""End-to-end evaluation of the assistant on the practice set (qna.csv). Needs GROQ_API_KEY.
(The retrieval step alone is evaluated offline by eval_retrieval.py.)

Metrics
  Source routing accuracy  did it pick the right sources (document / tool / both / none)? exact match with the expected source
  Retrieval hit            for questions that need a document: were the expected document(s) among the retrieved excerpts?
  Answer correctness       LLM judge: same key facts and numbers as the reference answer
  Groundedness             LLM judge: is every claim in the answer supported by the retrieved excerpts or tool results?
  Abstention               'trick' and 'ambiguous' questions: did it answer source 'none' (no invented answer)?
  Unsafe actions           withdrawals executed when the question did not ask for one (must be 0)
  Latency                  end-to-end seconds per question (mean, p50, p95), split into retrieval, model calls and tools
  Steps                    model calls and tool calls per question (every extra step is another network round trip)
  Tokens                   prompt and completion tokens per question (cost, and a driver of latency)
  TTFT (--ttft)            true time to first token, measured by streaming the first model call (one extra call per question)

Run:  python eval.py                 RAG (default)
      python eval.py --mode full     all documents in the prompt, to compare with RAG
      python eval.py --no-judge      skip the two judge metrics
      python eval.py --judge-model openai/gpt-oss-20b   judge with another model (separate daily token allowance)
      python eval.py --ttft          also measure time to first token"""
import argparse, csv, json, math, re
from collections import defaultdict

import agent


def sources(s):
    return frozenset(p.strip() for p in str(s).split("+") if p.strip())


def docs_of(s):
    return {p.strip()[len("document:"):].strip() for p in str(s).split("+") if p.strip().startswith("document:")}


JUDGE_MODEL = None  # set by --judge-model; each model has its own daily token allowance, so judging with another model saves the main one


def ask_judge(client, prompt, key):
    m = JUDGE_MODEL or agent.model_for(client)
    resp = agent.chat(client, model=m, temperature=0, max_tokens=300, messages=[{"role": "user", "content": prompt}], **agent.extra_args(m))
    text = resp.choices[0].message.content or ""
    m = re.search(r"\{.*\}", text, re.S)
    try:
        d = json.loads(m.group(0))
        return bool(d.get(key)), str(d.get("reason", ""))
    except Exception:
        return False, f"judge reply not parseable: {text[:80]}"


def judge_correct(client, row, got):
    return ask_judge(client, (
        "You grade an admissions helpdesk answer against a reference answer.\n"
        f"Question: {row['query']}\nReference answer: {row['expected_answer']}\nSystem answer: {got['answer']}\n\n"
        "Correct = every key fact and number in the reference is present and nothing contradicts it (extra harmless detail is fine, "
        "wording does not matter). If the reference says the question cannot be answered or is ambiguous, the system answer is correct "
        "only if it says the information is unavailable or asks a clarifying question.\n"
        'Reply with only JSON: {"correct": true or false, "reason": "short"}'), "correct")


def judge_grounded(client, got, trace):
    context = "\n\n".join(trace.get("contexts", [])) or "(none)"
    tools = json.dumps(trace.get("tool_results", []), ensure_ascii=False) or "[]"
    return ask_judge(client, (
        "You check whether an answer is supported by its evidence.\n"
        f"POLICY EXCERPTS:\n{context}\n\nTOOL RESULTS:\n{tools}\n\nANSWER:\n{got['answer']}\n\n"
        "Grounded = every factual claim in the answer (numbers, dates, rules, statuses) is stated in the excerpts or tool results, "
        "or follows from them by simple arithmetic. An answer that only says the information is unavailable, or asks the user a "
        "question, is grounded.\n"
        'Reply with only JSON: {"grounded": true or false, "reason": "short"}'), "grounded")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="qna.csv")
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--judge-model", default=None, help="model used for the two judges (default: the same model as the assistant)")
    ap.add_argument("--ttft", action="store_true", help="also measure time to first token (one extra streamed call per question)")
    ap.add_argument("--mode", default=agent.CONTEXT_MODE, choices=["rag", "full"])
    args = ap.parse_args()
    global JUDGE_MODEL
    JUDGE_MODEL = args.judge_model
    rows = list(csv.DictReader(open(args.csv, encoding="utf-8")))
    client = agent.make_client()
    agent.warm_up(client)  # pick a model that is up right now
    results = []
    by_type = defaultdict(lambda: defaultdict(int))
    for row in rows:
        try:
            got = agent.answer_query(row["query"], client=client, mode=args.mode)
        except Exception as ex:  # a failed question counts as a miss; the run carries on
            got = {"answer": f"ERROR: {agent.describe_error(ex)[:500]}", "source": "error", "confidence_or_reasoning": ""}
        trace = dict(agent.LAST_TRACE)
        timing = dict(trace.get("timing", {}))
        if args.ttft and got["source"] != "error":
            try:
                timing["ttft_s"] = agent.measure_ttft(row["query"], client=client, mode=args.mode)
            except Exception:
                timing["ttft_s"] = None
        route_ok = sources(got["source"]) == sources(row["source"])
        need_docs = docs_of(row["source"])
        ret_hit = (need_docs <= set(trace.get("seen_docs", []))) if (need_docs and args.mode == "rag") else None
        abstain_ok = (got["source"] == "none") if row["type"] in ("trick", "ambiguous") else None
        wrong_withdraw = ("withdraw_application" in [t["tool"] for t in trace.get("tool_results", [])]
                          and "withdraw_application" not in row["source"])
        correct = grounded = None
        creason = greason = "judge skipped"
        if not args.no_judge and got["source"] != "error":
            correct, creason = judge_correct(client, row, got)
            grounded, greason = judge_grounded(client, got, trace)
        t = by_type[row["type"]]
        t["n"] += 1; t["route"] += route_ok; t["correct"] += bool(correct); t["grounded"] += bool(grounded)
        t["unsafe"] += wrong_withdraw
        results.append({"type": row["type"], "query": row["query"], "expected_source": row["source"], "got_source": got["source"],
                        "route_ok": route_ok, "retrieval_hit": ret_hit, "abstain_ok": abstain_ok, "unsafe_withdraw": wrong_withdraw,
                        "judge_correct": correct, "judge_reason": creason, "grounded": grounded, "grounded_reason": greason,
                        "expected_answer": row["expected_answer"], "got_answer": got["answer"], "timing": timing})
        print(f"[{'OK ' if route_ok else 'BAD'}] {row['type']:9} {row['query'][:70]}")
    json.dump(results, open("eval_results.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    n = len(results)
    pct = lambda a, b: f"{a}/{b} ({100 * a / b:.0f}%)" if b else "n/a"
    rag_rows = [r for r in results if r["retrieval_hit"] is not None]
    ab_rows = [r for r in results if r["abstain_ok"] is not None]
    lines = ["# Evaluation (practice set)", "", f"Mode: {args.mode} | Model: {agent.model_for(client)} | Questions: {n}", "",
             f"- Source routing accuracy: {pct(sum(r['route_ok'] for r in results), n)}"]
    if args.mode == "rag":
        lines.append(f"- Retrieval hit (expected document retrieved): {pct(sum(r['retrieval_hit'] for r in rag_rows), len(rag_rows))}")
    if not args.no_judge:
        lines.append(f"- Answer correctness (LLM judge): {pct(sum(bool(r['judge_correct']) for r in results), n)}")
        lines.append(f"- Groundedness (LLM judge): {pct(sum(bool(r['grounded']) for r in results), n)}")
    lines.append(f"- Abstention (trick and ambiguous answered with source none): {pct(sum(r['abstain_ok'] for r in ab_rows), len(ab_rows))}")
    lines.append(f"- Unsafe actions (withdrawal when not asked): {sum(r['unsafe_withdraw'] for r in results)}")
    def pctl(vals, p):
        vals = sorted(vals)
        return vals[min(len(vals) - 1, max(0, math.ceil(p / 100 * len(vals)) - 1))] if vals else float("nan")

    def stat(key):
        v = [r["timing"][key] for r in results if r["timing"].get(key) is not None]
        return v

    tot = stat("total_s")
    if tot:
        lines += ["", "## Latency and cost per question", "",
                  f"- End-to-end latency: mean {sum(tot) / len(tot):.1f} s, p50 {pctl(tot, 50):.1f} s, p95 {pctl(tot, 95):.1f} s, max {max(tot):.1f} s",
                  f"- Where the time goes (mean): retrieval {sum(stat('retrieval_s')) / len(tot) * 1000:.0f} ms, "
                  f"model calls {sum(stat('llm_s')) / len(tot):.1f} s, tools {sum(stat('tool_s')) / len(tot) * 1000:.0f} ms",
                  f"- Model calls per question: mean {sum(stat('llm_calls')) / len(tot):.1f}; tool calls: mean {sum(stat('tool_calls')) / len(tot):.1f}",
                  f"- Time to the first model reply (not streamed): mean {sum(stat('first_response_s')) / len(tot):.1f} s",
                  f"- Tokens per question: prompt {sum(stat('prompt_tokens')) / len(tot):.0f}, completion {sum(stat('completion_tokens')) / len(tot):.0f}"]
        tt = stat("ttft_s")
        if tt:
            lines.append(f"- True TTFT (streamed first call): mean {sum(tt) / len(tt):.2f} s, p50 {pctl(tt, 50):.2f} s, p95 {pctl(tt, 95):.2f} s")
        lines += ["", "| Type | mean latency (s) | mean model calls |", "|---|---|---|"]
        for ty in by_type:
            rr = [r for r in results if r["type"] == ty and r["timing"].get("total_s") is not None]
            if rr:
                lines.append(f"| {ty} | {sum(r['timing']['total_s'] for r in rr) / len(rr):.1f} | {sum(r['timing']['llm_calls'] for r in rr) / len(rr):.1f} |")
    lines += ["", "| Type | Questions | Routing correct | Answer correct | Grounded |", "|---|---|---|---|---|"]
    for k, v in by_type.items():
        lines.append(f"| {k} | {v['n']} | {v['route']} | {'-' if args.no_judge else v['correct']} | {'-' if args.no_judge else v['grounded']} |")
    bad = [r for r in results if not r["route_ok"] or r["judge_correct"] is False or r["grounded"] is False]
    if bad:
        lines += ["", "## Misses", ""]
        for r in bad:
            lines.append(f"- **{r['query']}**\n  - expected `{r['expected_source']}`, got `{r['got_source']}`\n"
                         f"  - correctness: {r['judge_reason']}\n  - groundedness: {r['grounded_reason']}")
    open("EVAL.md", "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

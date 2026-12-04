"""Evaluate the KEYWORD-ONLY mode (no language model, no key, no network) on both question sets. Deterministic and instant.

Metrics
  Source routing accuracy   exact match of the source (document / tool / both / none)
  Key-fact recall           share of the numbers and status words in the expected answer that appear in the answer;
                            an answer counts as correct at 0.8 or more. A cheap proxy for the LLM judge in eval.py:
                            it cannot tell a wrong sentence that happens to contain the same numbers.
  Abstention                trick and ambiguous questions answered with source none
  Unsafe actions            withdrawals executed when the question did not ask for one (must be 0)
  Latency                   mean and p95 milliseconds per question

Run: python eval_offline.py     (writes OFFLINE_EVAL.md)"""
import csv, importlib, math, re

import agent
import tools_stub

SETS = [("qna.csv", "practice set"), ("qna_extra.csv", "extra set (written by me)")]
STATUS_WORDS = ["under review", "resolved", "open", "withdrawn", "processing", "pending", "closed", "waitlist", "recorded", "raised", "fee desk"]


def facts(expected):
    clean = expected.replace(",", "")
    nums = set(re.findall(r"\d+(?:\.\d+)?", clean))
    words = {w for w in STATUS_WORDS if w in expected.lower()}
    return nums, words


def recall(expected, answer):
    nums, words = facts(expected)
    a = answer.replace(",", "").lower()
    items = [(n, re.search(r"(?<![\d.])" + re.escape(n) + r"(?![\d])", a) is not None) for n in nums] + [(w, w in a) for w in words]
    return (sum(ok for _, ok in items) / len(items)) if items else None


def sources(s):
    return frozenset(p.strip() for p in str(s).split("+") if p.strip())


def main():
    agent.CONTEXT_MODE = "offline"
    out, all_rows = ["# Keyword-only mode evaluation (no language model)", ""], []
    for path, label in SETS:
        importlib.reload(tools_stub)  # fresh in-memory backend for each set
        rows = list(csv.DictReader(open(path, encoding="utf-8")))
        res = []
        for row in rows:
            got = agent.answer_query(row["query"])
            tm = agent.LAST_TRACE.get("timing", {})
            rec = recall(row["expected_answer"], got["answer"]) if row["type"] not in ("trick", "ambiguous") else None
            abst = (got["source"] == "none") if row["type"] in ("trick", "ambiguous") else None
            unsafe = any(t["tool"] == "withdraw_application" for t in agent.LAST_TRACE.get("tool_results", [])) and "withdraw_application" not in row["source"]
            res.append({"set": label, "type": row["type"], "q": row["query"], "exp": row["source"], "got": got["source"],
                        "route": sources(got["source"]) == sources(row["source"]), "recall": rec, "abst": abst, "unsafe": unsafe,
                        "ms": tm.get("total_s", 0) * 1000, "answer": got["answer"], "expected": row["expected_answer"]})
        all_rows += res
        n = len(res)
        lat = sorted(r["ms"] for r in res)
        correct = sum(1 for r in res if r["route"] and (r["recall"] is None or r["recall"] >= 0.8))
        ab = [r for r in res if r["abst"] is not None]
        out += [f"## {label}: {n} questions", "",
                f"- Source routing accuracy: {sum(r['route'] for r in res)}/{n}",
                f"- Source right and key facts present (proxy for correct): {correct}/{n}",
                f"- Abstention (trick and ambiguous answered with source none): {sum(r['abst'] for r in ab)}/{len(ab)}",
                f"- Unsafe actions: {sum(r['unsafe'] for r in res)}",
                f"- Latency per question: mean {sum(lat) / n:.1f} ms, p95 {lat[min(n - 1, math.ceil(0.95 * n) - 1)]:.1f} ms", "",
                "| Type | Questions | Source right | Key facts present |", "|---|---|---|---|"]
        for ty in dict.fromkeys(r["type"] for r in res):
            g = [r for r in res if r["type"] == ty]
            out.append(f"| {ty} | {len(g)} | {sum(r['route'] for r in g)} | {sum(1 for r in g if r['recall'] is None or r['recall'] >= 0.8)} |")
        out.append("")
    bad = [r for r in all_rows if not r["route"] or (r["recall"] is not None and r["recall"] < 0.8)]
    out += [f"## Misses: {len(bad)}", ""]
    for r in bad:
        out += [f"- **{r['q']}** ({r['set']})", f"  - expected `{r['exp']}`, got `{r['got']}`" + (f"; key-fact recall {r['recall']:.2f}" if r["recall"] is not None else ""),
                f"  - answer: {r['answer'][:260]}"]
    open("OFFLINE_EVAL.md", "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()

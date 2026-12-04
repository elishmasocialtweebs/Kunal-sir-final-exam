"""Smart Admissions & Fee Helpdesk Assistant (Atlas SkillTech University).
Run:  python run.py --queries queries.json --out results.json
queries.json is a JSON list of query strings. The logic lives in agent.py."""
import argparse, json


def answer_query(query: str) -> dict:
    from agent import answer_query as agent_answer
    return agent_answer(query, fallback=True)  # if the model service fails, answer in keyword mode instead of an error


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    queries = json.load(open(args.queries, encoding="utf-8"))
    results = []
    for q in queries:
        try:
            results.append(answer_query(q))
        except Exception as e:  # one bad query must never crash the whole run
            results.append({"query": q, "answer": "System error while answering.", "source": "none",
                            "confidence_or_reasoning": f"exception: {e}"})
    json.dump(results, open(args.out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()

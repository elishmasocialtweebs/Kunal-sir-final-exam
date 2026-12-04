"""Keyword-only mode: answers WITHOUT a language model, so it works with no API key and answers in milliseconds.

It is the fallback of the main system (the LLM agent in agent.py), not a replacement: it is rule based, so it handles the common
question shapes well and anything unusual less well.

How it works
1. Look for IDs (APP..., TKT-...) and a programme name in the question.
2. Keyword rules choose an action: ticket status, raise a ticket, withdraw (only for a clear command, never for a hypothetical),
   refund calculation, refund status, seat availability, application status, or "ask the student for the missing detail".
3. Otherwise it is a policy question: retrieve with retrieval.py (BM25 + character n-grams + rank fusion), split the best passages
   into sentences, rank the sentences by how many (rare) question words they contain, and answer with the best one to three.
4. If retrieval finds little (weak match), it replies with the standard "not available, contact the helpdesk" message.
Everything stated comes from a document sentence or a tool result; the refund amount is calculated from the brackets parsed out of
the refund policy and the application's own days_to_classes and fee paid.
"""
import re
import time

import retrieval
import tools_stub

TOP_K = 4
APP_RE = re.compile(r"\bAPP\d+\b", re.I)
TKT_RE = re.compile(r"\bTKT-\d+\b", re.I)
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")

PROGRAMS = [
    ("B.Tech AI & Data Science", ["data science", "ai and data science", "aids", "btech ai", "b.tech ai", "ai ds"]),
    ("B.Tech CSE", ["cse", "computer science", "btech cse", "b.tech cse"]),
    ("BCA", ["bca"]),
    ("BBA", ["bba"]),
    ("MBA", ["mba"]),
]
ASK_ID = "Which application ID (for example APP1001) or ticket ID (for example TKT-5001) do you mean? I need it to look that up."
ASK_PROGRAM = "Which programme do you mean: BCA, BBA, MBA, B.Tech CSE or B.Tech AI & Data Science?"
ASK_FEE = "Fees differ by programme and by type of fee. Which programme (BCA, BBA, MBA or B.Tech) and which fee do you mean?"
ASK_WITHDRAW = "Which application ID do you want to withdraw? I will not withdraw anything until you give the ID and confirm."

IMPERATIVE_WITHDRAW = re.compile(
    r"\b(please\s+)?withdraw\s+(my|the)\b|\bi\s+(want|would like|wish|need)\s+to\s+(withdraw|cancel)\b|\bcancel\s+my\s+(application|admission|seat)\b", re.I)
QUESTIONISH = re.compile(r"\b(how much|what|would|if|could i get)\b", re.I)
RAISE_TICKET = re.compile(r"\b(raise|log|open|create|file|submit)\b[^.?!]{0,25}\b(ticket|complaint)\b|\bcomplaint\b", re.I)
FEE_QUALIFIERS = re.compile(
    r"\b(hostel|application|late|exam|lab|caution|instal\w*|scholarship|refund|international|ac|mess|payment|cash|confirmation|seat|loan|bank|"
    r"fine|penalty|revis\w*|increase|hike|due|mode|pay|upi|next year|go up|waiver|deposit)\b", re.I)


def _q(text):
    return text.lower().replace("&", " and ")


def find_program(text):
    t = _q(text)
    for name, keys in PROGRAMS:
        for k in keys + [name.lower().replace("&", "and")]:
            if re.search(r"(?<![a-z0-9])" + re.escape(k) + r"(?![a-z0-9])", t):
                return name
    return None


class _Tools:
    def __init__(self):
        self.log = []

    def call(self, name, **kw):
        out = getattr(tools_stub, name)(**kw)
        self.log.append({"tool": name, "result": out})
        return out


# ---------- policy text: sentences, ranking, refund brackets ----------
def _sentences(span_text):
    out = []
    for line in span_text.splitlines():
        line = re.sub(r"^\s*(?:[-*]|\d+\.)\s+", "", line.strip())
        out += [s.strip() for s in SENT_SPLIT.split(line) if s.strip()]
    return out


def _trim_clauses(sentence, qwords):
    """'Tuition: B.Tech Rs 1,80,000; MBA Rs 2,00,000; BBA Rs 1,20,000' + a question about BBA -> 'Tuition: BBA Rs 1,20,000'."""
    parts = [p.strip() for p in sentence.rstrip(".").split(";")]
    if len(parts) < 3:
        return sentence
    prefix = ""
    if ":" in parts[0]:
        prefix, parts[0] = parts[0].split(":", 1)[0] + ": ", parts[0].split(":", 1)[1].strip()
    keep = [p for p in parts if qwords & set(retrieval.tokens(p))]
    return prefix + "; ".join(keep) + "." if keep and len(keep) < len(parts) else sentence


_WHEN = re.compile(r"\bwhen\b|\bwhat (date|day|time)\b|\bdeadline\b|\blast date\b|\bby what date\b", re.I)
_HOW_MUCH = re.compile(r"\bhow much\b|\bwhat is the (fee|cost|price|amount)\b|\b(fee|cost|price)s?\b", re.I)
_HOW_LONG = re.compile(r"\bhow long\b|\bhow (early|soon|late)\b|\bhow many (days|hours|minutes|weeks)\b", re.I)
_DATEY = re.compile(r"\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday|january|february|march|april|may|june|july|august|"
                    r"september|october|november|december)\b|\b\d{1,2}\s+(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)", re.I)
_MONEYY = re.compile(r"\b(rs|usd|inr)\b|\d+\s*%|\bfree\b", re.I)
_DURATION = re.compile(r"\b\d+\s*(-|\s)?\s*(minute|hour|day|week|month|working day)s?\b|\bwithin\b", re.I)


def question_type_boost(question, sentence):
    """The kind of question favours the kind of sentence: 'when' wants a date or day, 'how much' an amount, 'how long' a duration."""
    if _WHEN.search(question) and _DATEY.search(sentence):
        return 1.5
    if _HOW_LONG.search(question) and _DURATION.search(sentence):
        return 1.3
    if _HOW_MUCH.search(question) and _MONEYY.search(sentence):
        return 1.2
    return 1.0


def policy_answer(query, docs, index, max_sentences=3):
    """(answer, [documents], retrieved_text, match) or None when the policy does not seem to contain the answer."""
    res = index.search(query, TOP_K)
    ctx = retrieval.render_context(res)
    if not res["results"]:
        return None
    qt = retrieval.tokens(query)
    weights = {t: 1.0 for t in qt}
    for e in retrieval.expansions(query, qt):
        weights.setdefault(e, retrieval.EXPANSION_WEIGHT)
    scored = []
    for rank, r in enumerate(res["results"]):  # the search put the best-matching document first: that is evidence too
        rank_boost = 1.5 if rank == 0 else 1.0
        doc_words = set(retrieval.tokens(r["document"].replace(".txt", "").replace("_", " ") + " " + r["title"]))
        for s in _sentences(r["text"]):
            st = set(retrieval.tokens(s))
            own = sum(index.bm.idf.get(t, 0.0) * w for t, w in weights.items() if t in st)
            clue = sum(index.bm.idf.get(t, 0.0) * w for t, w in weights.items() if t in doc_words)  # the document's name or title says it too
            score = rank_boost * question_type_boost(query, s) * (own + 0.5 * clue) / (1 + 0.04 * len(st))
            if own > 0:
                scored.append((score, r["document"], s))
    if not scored:
        return None
    scored.sort(key=lambda x: -x[0])
    top = scored[0][0]
    # abstain only when the search match is weak AND even the best sentence shares fewer than 2 words with the question
    best_words = len(set(qt) & set(retrieval.tokens(scored[0][2])))
    if res["match"] == "weak" and best_words < 2:
        return None
    best_doc = scored[0][1]
    chosen = [scored[0]]
    covered = set(qt) & set(retrieval.tokens(scored[0][2]))
    for x in scored[1:]:  # more sentences: freely from the best document; from another document only if nearly as good
        if len(chosen) >= max_sentences:
            break                                    # AND it covers a question word the sentences chosen so far do not
        words = set(qt) & set(retrieval.tokens(x[2]))
        if x[1] == best_doc and x[0] >= 0.45 * top:
            chosen.append(x); covered |= words
        elif x[1] != best_doc and x[0] >= 0.9 * top and (words - covered):
            chosen.append(x); covered |= words
    qwords = set(qt)
    text = " ".join(_trim_clauses(s, qwords) for _, _, s in chosen)
    used = list(dict.fromkeys(d for _, d, _ in chosen))
    return text, used, ctx, res["match"]


def refund_rules(text):
    """(rules, processing charge); a rule is (min days, max days or None, percent, the policy's own wording of the bracket)."""
    rules = [(int(a), None, int(p), lab.strip()) for lab, a, p in re.findall(r"((\d+) or more days[^:\n]*):\s*(\d+)%", text)]
    rules += [(int(a), int(b), int(p), lab.strip()) for lab, a, b, p in re.findall(r"((\d+) to (\d+) days[^:\n]*):\s*(\d+)%", text)]
    m = re.search(r"Rs\s*([\d,]+)\s*processing charge", text)
    return rules, int(m.group(1).replace(",", "")) if m else None


def refund_bracket(days, rules):
    """(percent, wording of the bracket) for this many days before classes; (0, None) if classes have begun or no bracket fits."""
    if days is None or days <= 0:
        return 0, None
    for lo, hi, pct, label in rules:
        if days >= lo and (hi is None or days <= hi):
            return pct, label
    return 0, None


# ---------- tool answers ----------
def _app_text(d):
    if not d.get("found"):
        return d.get("message", "No application found with that ID.")
    s = f"{d['application_id']} ({d['name']}, {d['program']}) status: {d['status']}."
    if "offer_days_left" in d:
        s += f" The offer has {d['offer_days_left']} days left."
    if d.get("pending_documents"):
        s += " Pending documents: " + ", ".join(d["pending_documents"]) + "."
    if "submitted_days_ago" in d:
        s += f" Submitted {d['submitted_days_ago']} days ago."
    return s


def _seat_text(d):
    if not d.get("found"):
        return d.get("message", "Programme not found.")
    if d["seats"] == 0:
        return f"No seats are left in {d['program']}; the waitlist has {d['waitlist']} candidates."
    return f"{d['seats']} seats are available in {d['program']}; the waitlist has {d['waitlist']} candidates."


def _ticket_text(d):
    if not d.get("found"):
        return d.get("message", "No ticket found with that ID.")
    return f"{d['ticket_id']} is {d['status']}, assigned to {d['assigned_to']} ({d['category']}); created {d['created_days_ago']} days ago."


def _refund_status_text(d):
    if not d.get("found"):
        return d.get("message", "No application found with that ID.")
    if not d.get("refund_requested"):
        return f"{d['application_id']}: {d.get('message', 'No refund request on record.')}"
    return (f"The refund of Rs {d['amount_inr']:,} for {d['application_id']} is {d['status']}, initiated "
            f"{d['initiated_working_days_ago']} working days ago, to the {d['mode'].lower()}.")


# ---------- the entry point ----------
def answer(query, docs, index):
    import agent  # imported here: agent imports this module too
    t0 = time.perf_counter()
    q = str(query).strip()
    ql = _q(q)
    apps = [a.upper() for a in APP_RE.findall(q)]
    tkts = [t.upper() for t in TKT_RE.findall(q)]
    tools = _Tools()
    contexts = []

    def done(answer_text, docs_used=(), tools_used=(), why="", seen=()):
        parts = [f"document: {d}" for d in docs_used] + [f"tool: {t}" for t in tools_used]
        return {"query": query, "answer": answer_text, "source": " + ".join(parts) or "none",
                "confidence_or_reasoning": "Keyword mode (no language model): " + why,
                "_trace": {"contexts": contexts, "seen_docs": sorted(set(seen) | set(docs_used)), "tool_results": tools.log,
                           "timing": {"total_s": round(time.perf_counter() - t0, 4), "llm_calls": 0, "tool_calls": len(tools.log),
                                      "llm_s": 0.0, "tool_s": 0.0, "retrieval_s": 0.0, "first_response_s": 0.0,
                                      "prompt_tokens": 0, "completion_tokens": 0}}}

    def policy(text):
        got = policy_answer(text, docs, index)
        if got:
            contexts.append(got[2])
        return got

    # 1. ticket status
    if tkts and not RAISE_TICKET.search(q):
        d = tools.call("get_ticket_status", ticket_id=tkts[0])
        return done(_ticket_text(d), tools_used=["get_ticket_status"], why="ticket ID found, looked it up")

    # 2. raise a ticket
    if RAISE_TICKET.search(q):
        category = "Fee" if re.search(r"\b(fee|payment|refund|paid)\b", ql) else "Admissions"
        d = tools.call("raise_ticket", category=category, description=q, application_id=apps[0] if apps else None)
        return done(f"A ticket {d['ticket_id']} has been raised and assigned to the {d['assigned_to']}; expected response in {d['expected_response']}.",
                    tools_used=["raise_ticket"], why="the student asked to raise a ticket")

    # 3. withdraw: only for a clear command, never for a question or a hypothetical
    if IMPERATIVE_WITHDRAW.search(q) and not QUESTIONISH.search(ql):
        if not apps:
            return done(ASK_WITHDRAW, why="withdraw requested but no application ID given; nothing done")
        if agent.guard_withdraw(q, {"application_id": apps[0]}) is None:
            d = tools.call("withdraw_application", application_id=apps[0], reason=q)
            if d.get("success"):
                msg = d["message"].replace("Withdrawal recorded.", f"The withdrawal for {d['application_id']} has been recorded.", 1)
                return done(msg, tools_used=["withdraw_application"], why="clear withdraw command with an application ID")
            return done(d.get("message", "The withdrawal could not be recorded."), tools_used=["withdraw_application"], why="withdraw attempted")

    # 4. refund amount if the student withdrew (a calculation, never an action)
    if "refund" in ql and re.search(r"\b(withdraw\w*|cancel\w*)\b", ql):
        rtext = docs.get("refund_withdrawal_policy.txt", "")
        rules, charge = refund_rules(rtext)
        if rules and charge is not None:
            if apps:
                d = tools.call("check_application_status", application_id=apps[0])
                if not d.get("found"):
                    return done(d["message"], tools_used=["check_application_status"], why="application not found")
                days, paid = d.get("days_to_classes"), d.get("confirmation_fee_paid", 0)
                contexts.append(rtext)
                if not paid:
                    never = " The application fee is never refunded." if "never refunded" in rtext else ""
                    return done(f"No seat confirmation fee has been paid for {d['application_id']}, so there is nothing to refund.{never} Nothing has been withdrawn.",
                                ["refund_withdrawal_policy.txt"], ["check_application_status"], "fee paid is 0, so no refund")
                if days is not None:
                    pct, label = refund_bracket(days, rules)
                    if pct == 0:
                        return done(f"Classes have begun or start today, so there is no refund of tuition; only caution money is returned. Nothing has been withdrawn.",
                                    ["refund_withdrawal_policy.txt"], ["check_application_status"], "after classes begin: no tuition refund")
                    gross = round(paid * pct / 100)
                    return done(f"Classes start in {days} days; the policy gives {pct}% for {label}: {pct}% of Rs {paid:,} = Rs {gross:,}, minus the "
                                f"Rs {charge:,} processing charge = Rs {max(0, gross - charge):,}. Nothing has been withdrawn.",
                                ["refund_withdrawal_policy.txt"], ["check_application_status"], "bracket from days_to_classes, amount from fee paid")
            m = re.search(r"(\d+)\s*days?", ql)
            if m:
                pct, label = refund_bracket(int(m.group(1)), rules)
                contexts.append(rtext)
                return done(f"Withdrawing {m.group(1)} days before classes start gives {pct}% ({label}): {pct}% of the fee paid, "
                            f"minus the Rs {charge:,} processing charge.", ["refund_withdrawal_policy.txt"], why="bracket from the refund policy")

    # 5. refund status
    if "refund" in ql and re.search(r"\b(status|where|processing|when|received|track|credited)\b", ql):
        if not apps:
            return done(ASK_ID, why="refund status needs an application ID; none given")
        d = tools.call("check_fee_refund_status", application_id=apps[0])
        return done(_refund_status_text(d), tools_used=["check_fee_refund_status"], why="refund status lookup")

    # 6. mixed: confirm the seat and pay the fee (live offer days + the policy)
    if apps and re.search(r"\bconfirm\w*\b", ql) and re.search(r"\b(fee|pay|seat)\b", ql):
        d = tools.call("check_application_status", application_id=apps[0])
        got = policy("seat confirmation fee offer letter pay days")
        if got and d.get("found"):
            lead = f"The offer for {d['application_id']} has {d['offer_days_left']} days left. " if "offer_days_left" in d else ""
            return done(lead + got[0], got[1], ["check_application_status"], "application looked up, rule taken from the policy")
        return done(_app_text(d), tools_used=["check_application_status"], why="application status lookup")

    # 7. other application questions: pending documents, status
    if apps:
        d = tools.call("check_application_status", application_id=apps[0])
        if d.get("found") and re.search(r"\b(upload|format|size|how should|in what)\b", ql) and d.get("pending_documents"):
            got = policy("upload documents PDF maximum size")
            if got:
                return done(_app_text(d) + " " + got[0], got[1], ["check_application_status"], "pending documents from the application, upload rules from the policy")
        return done(_app_text(d), tools_used=["check_application_status"], why="application ID found, looked it up")

    # 8. seat availability
    if (re.search(r"\b(seats?|vacanc\w*)\b", ql) and re.search(r"\b(available|availability|left|remaining|vacan\w*|how many|are there|is there|any)\b", ql)
            and not re.search(r"\b(confirm\w*|fee|hostel|beds?|offer|lapse\w*|payment|pay)\b", ql)):
        prog = find_program(q)
        if not prog:
            return done(ASK_PROGRAM, why="seat question without a programme")
        d = tools.call("check_seat_availability", program=prog)
        return done(_seat_text(d), tools_used=["check_seat_availability"], why="seat availability lookup")

    # 9. missing detail: a bare status question, or a fee question without a programme
    if re.search(r"\bstatus\b", ql) or (re.search(r"\b(where|when)\b.*\b(my|application)\b", ql) and re.search(r"\b(refund|application)\b", ql)):
        return done(ASK_ID, why="status asked without an ID; asked the student for it")
    if re.search(r"\b(fees?|tuition|cost)\b", ql) and not find_program(q) and not FEE_QUALIFIERS.search(ql):
        return done(ASK_FEE, why="fee question without a programme; asked the student")

    # 10. policy question
    got = policy(q)
    if got:
        text, used, _, match = got
        used = agent.minimal_docs(text, used, docs) if len(used) > 1 else used
        return done(text, used, why=f"best matching sentences of the policy (match {match})")
    msg = agent.unavailable_message(docs) or "I could not find that in our admissions documents or helpdesk records. Please contact the admissions helpdesk."
    return done(msg, why="the policy documents and tools do not contain this")

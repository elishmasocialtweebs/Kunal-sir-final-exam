"""Atlas Admissions & Fee Helpdesk agent: RAG + tool calling.

Design
- RAG: the policy documents are indexed (retrieval.py: chunking, BM25 + character n-gram, rank fusion). For every
  question the top excerpts are retrieved and handed to the model; the model can also call `search_policy` with its own
  rewritten query when the first excerpts do not answer the question.
- Tools: the backend functions in tools_stub.py (live data and actions), a safe calculator, and a final
  `submit_answer` tool that forces the structured output.
- ATLAS_CONTEXT=full puts all documents in the prompt instead of retrieving (used only to compare against RAG).

The `source` field is NOT taken on trust from the model: it is built in code from the documents that really exist
and the backend tools that were really executed.
"""
import ast
import json
import os
import re
import time
from pathlib import Path

import retrieval
import tools_stub

HERE = Path(__file__).resolve().parent
DOCS_DIR = HERE / "docs"
MODEL = os.environ.get("ATLAS_MODEL", "")  # empty = choose automatically from what the provider offers
# Best first. All of these support tool calling on Groq; the first one the account can use is picked.
PREFERRED_MODELS = ["openai/gpt-oss-120b", "llama-3.3-70b-versatile", "meta-llama/llama-4-scout-17b-16e-instruct",
                    "openai/gpt-oss-20b", "qwen/qwen3.8-27b", "qwen/qwen3-32b", "llama-3.1-8b-instant"]
BASE_URL = os.environ.get("LLM_BASE_URL", "https://api.groq.com/openai/v1")
GROQ_URL, ANTHROPIC_URL = "https://api.groq.com/openai/v1", "https://api.anthropic.com/v1/"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
# preferred models per provider, best first; the first one the account can use is picked (see model_for)
PROVIDER_MODELS = {
    "groq": PREFERRED_MODELS,
    "anthropic": ["claude-sonnet-5-5", "claude-haiku-5-5", "claude-opus-5-5"],
    "openai": ["gpt-4.1", "gpt-4o", "gpt-4o-mini"],
    "gemini": ["gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.6-flash", "gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite"],
    "custom": [],
}
MODEL_HINTS = {"groq": ("llama", "gpt-oss"), "anthropic": ("claude",), "openai": ("gpt",), "gemini": ("gemini",), "custom": ()}
NOT_CHAT = ("guard", "safeguard", "embed", "tts", "image", "audio", "whisper", "orpheus", "imagen", "veo", "live", "aqa",
            "transcribe", "moderation", "vision", "robotics")
# environment variables that hold each provider's key, and its endpoint
PROVIDER_KEYS = {"groq": (["GROQ_API_KEY"], GROQ_URL), "anthropic": (["ANTHROPIC_API_KEY"], ANTHROPIC_URL),
                 "openai": (["OPENAI_API_KEY"], None), "gemini": (["GEMINI_API_KEY", "GOOGLE_API_KEY"], GEMINI_URL)}
_PROVIDER = ["groq"]  # set by make_client


def provider_config(env=None):
    """Which provider to use, from the keys present in the environment: (name, base_url, key) or None.
    LLM_PROVIDER (groq | anthropic | openai | gemini | custom) forces the choice. Otherwise: an explicit LLM_API_KEY
    (+ LLM_BASE_URL) first, then the first key found among Groq, Anthropic, OpenAI, Gemini."""
    env = os.environ if env is None else env
    forced = (env.get("LLM_PROVIDER") or "").strip().lower()
    if (env.get("LLM_API_KEY") and not forced) or (forced == "custom" and env.get("LLM_API_KEY")):
        return ("custom", env.get("LLM_BASE_URL") or GROQ_URL, env["LLM_API_KEY"])
    for name in ([forced] if forced in PROVIDER_KEYS else list(PROVIDER_KEYS)):
        keys, url = PROVIDER_KEYS[name]
        for k in keys:
            if env.get(k):
                return (name, env.get("LLM_BASE_URL") or url, env[k])
    return None

RETRIES, BACKOFF = 7, 2
MALFORMED_TEMPS = [0.3, 0.6, 0.9]  # a retry at temperature 0 would repeat the same broken output
MAX_TURNS = 8
TOP_K = 4  # chunks retrieved per search
SEARCH_METHOD = "hybrid"  # bm25 | ngram | hybrid | hybrid_doc (see eval_retrieval.py)
CONTEXT_MODE = os.environ.get("ATLAS_CONTEXT", "rag")  # "rag" = retrieve excerpts; "full" = all documents in the prompt (for comparison)
LAST_TRACE = {}  # what the last query saw (retrieved text, tool results); read by eval.py

BACKEND_TOOLS = ["check_application_status", "check_fee_refund_status", "check_seat_availability",
                 "withdraw_application", "raise_ticket", "get_ticket_status"]

_STR = {"type": "string"}
TOOL_DEFS = [
    {"name": "check_application_status",
     "description": "Live status of ONE application by ID (e.g. APP1002): status, programme, offer days left, fee paid, days to classes, pending documents. Use only when the student gave an application ID.",
     "input_schema": {"type": "object", "properties": {"application_id": _STR}, "required": ["application_id"]}},
    {"name": "check_fee_refund_status",
     "description": "Live status of a fee refund for ONE application ID. Use for 'where is my refund' questions, not for 'how much refund would I get' policy questions.",
     "input_schema": {"type": "object", "properties": {"application_id": _STR}, "required": ["application_id"]}},
    {"name": "check_seat_availability",
     "description": "Live seats and waitlist for a programme (e.g. BCA, MBA, BBA, B.Tech CSE, B.Tech AI & Data Science).",
     "input_schema": {"type": "object", "properties": {"program": _STR}, "required": ["program"]}},
    {"name": "withdraw_application",
     "description": "ACTION that changes data: withdraws an application. Call ONLY when the student clearly asks to withdraw now and gave the application ID. Never for hypothetical questions or when told not to withdraw.",
     "input_schema": {"type": "object", "properties": {"application_id": _STR, "reason": _STR}, "required": ["application_id"]}},
    {"name": "raise_ticket",
     "description": "ACTION that creates a helpdesk ticket. Use when the student asks to raise/log a ticket or complaint, or has a complex issue the documents cannot solve.",
     "input_schema": {"type": "object", "properties": {"category": _STR, "description": _STR, "application_id": _STR}, "required": ["category", "description"]}},
    {"name": "get_ticket_status",
     "description": "Live status of a helpdesk ticket by ID (e.g. TKT-5002).",
     "input_schema": {"type": "object", "properties": {"ticket_id": _STR}, "required": ["ticket_id"]}},
    {"name": "search_policy",
     "description": "Search the university policy documents. Returns the most relevant excerpts with their document names. Use a short keyword-style query in the policy's own words. Call again with different wording if the excerpts do not answer the question.",
     "input_schema": {"type": "object", "properties": {"query": _STR}, "required": ["query"]}},
    {"name": "calculate",
     "description": "Exact arithmetic. Use it for every sum, percentage or refund calculation. Supports numbers, + - * / and brackets, e.g. 25000*100/100-5000.",
     "input_schema": {"type": "object", "properties": {"expression": _STR}, "required": ["expression"]}},
    {"name": "submit_answer",
     "description": "FINAL step. Call exactly once when you have the answer (or need to ask the student a question).",
     "input_schema": {"type": "object", "properties": {
         "answer": {"type": "string", "description": "The reply to the student."},
         "documents_used": {"type": "array", "items": _STR, "description": "File names of the policy documents whose content you relied on, e.g. fee_structure.txt. Empty if none."},
         "tools_used": {"type": "array", "items": _STR, "description": "Names of backend tools whose results you relied on. Empty if none."},
         "reasoning": {"type": "string", "description": "One or two sentences: how the answer was derived."},
         "outcome": {"type": "string", "enum": ["answered", "clarification", "unavailable"],
                     "description": "answered = you answered from the policy text or tool results (including 'not found' reported by a tool); clarification = you are asking the student for missing details; unavailable = neither the policy text nor the tools contain the answer."}},
         "required": ["answer", "documents_used", "tools_used", "reasoning", "outcome"]}},
]

SYSTEM_RULES = """You are the Admissions & Fee Helpdesk Assistant of Atlas SkillTech University.

SOURCES OF TRUTH: only (1) the policy text given to you (retrieved excerpts, each headed by its file name) and (2) results returned by your tools. Never use outside knowledge and never state a fee, date, rule, name or number that is not in them.

HOW TO DECIDE
- Static policy (eligibility, fees, deadlines, scholarships, refund rules, hostel, loans, support hours...): answer from the policy text. Do not call backend tools for it.
- If the excerpts you were given do not contain the answer, call search_policy with a better query before giving up: short, in the policy's own words (for example "late fee", "refund percentage", "hostel beds"). Search at most twice. "match strength: weak" means the automatic search found little; search once more, and if nothing relevant appears, treat the information as not available.
- Live data about a specific application, ticket, refund or programme seats: call the matching backend tool.
- Mixed: call the tool first, then apply the policy text to the values the tool returned (for example days_to_classes picks the refund bracket).
- Use the calculate tool for every calculation. Refund = refund percentage x fee paid - Rs 5,000 processing charge (see refund policy). If no fee was paid, say there is nothing to refund.

NEVER GUESS
- If a tool needs an application ID, ticket ID or programme and the student did not give it, do NOT call a tool and do NOT invent one: ask a short clarifying question. Same for any vague question such as "What is the status?" (ask what they mean and for the ID).
- If the question can be answered only partly (for example a scholarship question with income but no 12th percentage), answer what the policy text allows and say exactly what is missing. State any assumption explicitly.
- If the answer is in neither the policy text nor tool results (cafeteria menu, exchange programmes, anything unrelated), set outcome to "unavailable". The system then replies with the helpline and email from the support-hours document, so keep your own answer text to one short sentence saying it is not available.
- If a tool says an ID or programme was not found, report that; do not guess another one.

ACTIONS
- withdraw_application changes data. Use it only if the student clearly asks to withdraw now and gives the ID. If they ask "how much refund if I withdraw" or say "do not withdraw yet", only look up their facts and explain; do not withdraw.
- After an action, report only what the tool returned (and any refund or next step the tool result itself mentions). Do not add policy explanations the student did not ask for.

STYLE: short, plain, 1 to 4 sentences, but COMPLETE: include every condition, exception and amount in the excerpts that directly bears on the question (for example what a fee is adjusted against, who a rule does not apply to, the deadline and what happens if it is missed). Answer for the situation the student described and do not add figures for other categories (for example international students, other programmes or other fee types) unless they asked. Do not add unrelated facts. Copy names, numbers and statuses exactly from the sources. Use "Rs" amounts as written in the documents.

FINISH by calling submit_answer once, with outcome set to "answered", "clarification" (you are asking the student for missing details) or "unavailable". In documents_used list only the policy files whose content you actually stated in your answer, using the single most direct file (add a second file only if your answer needs a fact that appears only there); do not list a file just because it was in the excerpts. In tools_used list the backend tools whose results you relied on. When you used both a document and a tool, list both. If you are only asking a question or have no valid answer, leave both lists empty."""


def load_docs(docs_dir=DOCS_DIR):
    docs = {p.name: p.read_text(encoding="utf-8").strip() for p in sorted(Path(docs_dir).glob("*.txt"))}
    if not docs:
        raise FileNotFoundError(f"No policy documents (*.txt) found in {docs_dir}")
    return docs


def build_system(docs, rag=True):
    if rag:
        return SYSTEM_RULES
    body = "\n\n".join(f"=== DOCUMENT: {name} ===\n{text}" for name, text in docs.items())
    return f"{SYSTEM_RULES}\n\nPOLICY DOCUMENTS\n\n{body}"


# ---------- safe calculator ----------
def calculate(expression):
    expr = re.sub(r"(?<=\d),(?=\d{3})", "", str(expression))

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return n.value
        if isinstance(n, ast.BinOp):
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Add): return a + b
            if isinstance(n.op, ast.Sub): return a - b
            if isinstance(n.op, ast.Mult): return a * b
            if isinstance(n.op, ast.Div): return a / b
        if isinstance(n, ast.UnaryOp):
            if isinstance(n.op, ast.USub): return -ev(n.operand)
            if isinstance(n.op, ast.UAdd): return ev(n.operand)
        raise ValueError("only numbers and + - * / ( ) are allowed")

    try:
        val = ev(ast.parse(expr, mode="eval"))
    except ZeroDivisionError:
        return {"error": "division by zero"}
    except (ValueError, SyntaxError) as e:
        return {"error": f"cannot calculate: {e}"}
    if isinstance(val, float):
        val = int(val) if val == int(val) else round(val, 2)
    return {"expression": str(expression), "result": val}


# ---------- guard for the one destructive action ----------
_WITHDRAW = re.compile(r"\b(withdraw|withdrawal|cancel)", re.I)
_NEGATED = re.compile(r"\b(do not|don't|dont|not yet|never|no need to|without)\b[^.?!]{0,30}\b(withdraw|cancel)", re.I)
_HYPOTHETICAL = re.compile(r"\bif i (?:were to |was to |would )?(?:withdraw|cancel)\b|\bwhat (?:if|happens if) i (?:withdraw|cancel)\b", re.I)


def guard_withdraw(query, args):
    """Return a reason to block withdraw_application, or None if the student really asked for it."""
    aid = str(args.get("application_id", "")).strip()
    if not aid or aid.upper() not in query.upper():
        return "the student did not give this application ID"
    if not _WITHDRAW.search(query):
        return "the student did not ask to withdraw"
    if _NEGATED.search(query) or _HYPOTHETICAL.search(query):
        return "the student asked a hypothetical question or said not to withdraw"
    return None


class Call:
    def __init__(self, name, args, result, executed):
        self.name, self.args, self.result, self.executed = name, args, result, executed


def execute_tool(name, args, query, calls):
    if name == "calculate":
        result, executed = calculate(args.get("expression", "")), True
    elif name not in BACKEND_TOOLS or not hasattr(tools_stub, name):
        result, executed = {"error": f"unknown tool {name}"}, False
    elif name == "withdraw_application" and guard_withdraw(query, args):
        result = {"success": False, "blocked": True,
                  "message": f"NOT EXECUTED: {guard_withdraw(query, args)}. Do not withdraw; explain using policy instead."}
        executed = False
    else:
        try:
            result, executed = getattr(tools_stub, name)(**args), True
        except Exception as e:  # bad arguments or a backend error must not crash the run
            result, executed = {"error": f"{type(e).__name__}: {e}"}, False
    calls.append(Call(name, args, result, executed))
    return result


# ---------- output ----------
def _doc_name(d, available):
    base = os.path.basename(str(d).strip())
    for cand in (base, base + ".txt"):
        if cand in available:
            return cand
    return None


def build_source(docs_used, tools_used, calls, available_docs):
    docs = []
    for d in docs_used or []:
        n = _doc_name(d, available_docs)
        if n and n not in docs:
            docs.append(n)
    ran = {c.name for c in calls if c.executed and c.name in BACKEND_TOOLS}
    tools = []
    for t in tools_used or []:
        if t in ran and t not in tools:
            tools.append(t)
    parts = [f"document: {d}" for d in docs] + [f"tool: {t}" for t in tools]
    return " + ".join(parts) if parts else "none"


def minimal_docs(answer, docs_used, doc_texts, covered_text=""):
    """Smallest set of cited documents that accounts for the answer (greedy set cover over the answer's content words).
    The first document is kept if it adds at least 1 answer word that the tool results do not cover, each further one only if it adds at least 2 new words.
    With no tool used, the best document is always kept. Ties go to the document the model listed first."""
    cand = [d for d in docs_used if d in doc_texts]
    if not cand or (len(cand) == 1 and not covered_text):
        return cand
    aw = set(retrieval.tokens(answer))
    covered, chosen, left = set(retrieval.tokens(covered_text)), [], list(cand)
    while left:
        gain = {d: len((aw & set(retrieval.tokens(doc_texts[d]))) - covered) for d in left}
        best = max(left, key=lambda d: (gain[d], -cand.index(d)))
        if gain[best] >= (1 if not chosen else 2) or (not chosen and not covered_text):
            chosen.append(best)
            covered |= aw & set(retrieval.tokens(doc_texts[best]))
            left.remove(best)
        else:
            break
    return chosen


def unavailable_message(doc_texts):
    """Standard reply when the documents and tools do not have the answer. The contact details are read from the
    support-hours document, nothing is invented (in particular no response time other than the one the document states)."""
    t = (doc_texts or {}).get("support_hours.txt", "")
    phone = re.search(r"Helpline:\s*([\d][\d\-\s]*\d)", t)
    email = re.search(r"Email:\s*(\S+@\S+?)\.(?:\s|$)", t)
    hours = re.search(r"(Monday to Saturday,\s*[^.]+)", t)
    reply = re.search(r"answered within ([^.]+)\.", t)
    if not (phone or email):
        return None
    ways = []
    if phone:
        ways.append(f"call the helpline on {phone.group(1).strip()}" + (f" ({hours.group(1).strip()})" if hours else ""))
    if email:
        ways.append(f"email {email.group(1)}" + (f" (emails are answered within {reply.group(1).strip()})" if reply else ""))
    msg = "I could not find that in our admissions documents or helpdesk records. You can " + " or ".join(ways) + "."
    if "ticket" in t.lower():
        msg += " Complex issues can also be raised as a helpdesk ticket."
    return msg


def finalize(query, payload, calls, docs, doc_texts=None):
    answer = str(payload.get("answer", "")).strip() or "I could not produce an answer for this question."
    reasoning = str(payload.get("reasoning", "")).strip()
    if payload.get("outcome") == "unavailable":
        msg = unavailable_message(doc_texts)
        if msg:
            return {"query": query, "answer": msg, "source": "none", "confidence_or_reasoning": reasoning or "Not found in the documents or tools."}
    blocked = [c for c in calls if c.name == "withdraw_application" and not c.executed]
    if blocked:
        reasoning = (reasoning + " " if reasoning else "") + "(Safety guard blocked withdraw_application: the student did not clearly ask to withdraw.)"
    docs_used = [n for n in (_doc_name(d, docs) for d in payload.get("documents_used") or []) if n]
    if doc_texts and docs_used:
        ran = {c.name for c in calls if c.executed and c.name in BACKEND_TOOLS}
        covered = " ".join(json.dumps(c.result, ensure_ascii=False) for c in calls
                           if c.executed and c.name in BACKEND_TOOLS and c.name in (payload.get("tools_used") or []) and c.name in ran)
        docs_used = minimal_docs(answer, docs_used, doc_texts, covered)
    return {"query": query, "answer": answer,
            "source": build_source(docs_used, payload.get("tools_used"), calls, docs),
            "confidence_or_reasoning": reasoning}


_BAD, _AVAIL = set(), {}


def _available(client):
    hit = _AVAIL.get(id(client))
    if hit and hit[0] is client:  # same object, not just a reused id() number
        return hit[1]
    try:
        avail = {str(m.id).replace("models/", "", 1) for m in client.models.list().data}
    except Exception:
        avail = None  # listing failed: fall back to the preferred list
    _AVAIL[id(client)] = (client, avail)
    return avail


def model_for(client):
    """ATLAS_MODEL if set; otherwise the best preferred model of the current provider that this account can use."""
    if MODEL:
        return MODEL
    preferred = PROVIDER_MODELS.get(_PROVIDER[0]) or PREFERRED_MODELS
    avail = _available(client)
    if avail is None:
        pool = list(preferred)
    else:
        hints = MODEL_HINTS.get(_PROVIDER[0], ())
        pool = [m for m in preferred if m in avail] + \
            sorted((m for m in avail if hints and any(h in m for h in hints) and not any(x in m for x in NOT_CHAT)
                    and m not in preferred), reverse=True)
    pool = [m for m in pool if m not in _BAD] or pool
    return pool[0] if pool else (preferred[0] if preferred else "")


REASONING = os.environ.get("ATLAS_REASONING", "low")  # "low" thinks less (faster); "off" sends nothing; "medium"/"high" think more
SLOW_PROBE_S = 8  # a model that needs longer than this for a tiny message is treated as slow right now


def extra_args(model):
    """Extra request settings that make answers faster. Only for models known to understand them; if a provider
    rejects the setting, chat() drops it and retries."""
    if REASONING in ("", "off", "none"):
        return {}
    if _PROVIDER[0] == "gemini" or (_PROVIDER[0] == "groq" and "gpt-oss" in str(model)):
        return {"reasoning_effort": REASONING}
    return {}


def warm_up(client, say=print, max_models=6):
    """Find a model that is up right now: send each candidate a tiny message and skip the ones that are busy (503), retired (404)
    or out of quota (429); the first that answers becomes the one used. Returns its name. Costs a few tokens."""
    if MODEL:
        say(f"Using model {MODEL} (set by ATLAS_MODEL)")
        return MODEL
    probe = client.with_options(timeout=20, max_retries=0) if hasattr(client, "with_options") else client
    works_slowly = []  # (seconds, model): answered, but slower than SLOW_PROBE_S
    for _ in range(max_models):
        m = model_for(client)
        t0 = time.perf_counter()
        try:
            probe.chat.completions.create(model=m, messages=[{"role": "user", "content": "Reply OK"}], max_tokens=8, **extra_args(m))
            dt = time.perf_counter() - t0
            if dt <= SLOW_PROBE_S:
                say(f"Using model {m} (answered in {dt:.1f} s)")
                return m
            say(f"Model {m} works but is slow right now ({dt:.1f} s); checking the next one")
            works_slowly.append((dt, m))
            _BAD.add(m)
        except Exception as e:
            status = getattr(e, "status_code", None)
            if status in (401, 403) or (status == 400 and "api key" in describe_error(e).lower()):
                # a rejected key is not a reason to try other models (Gemini reports it as a 400 "Please pass a valid API key")
                raise RuntimeError("The API key was rejected by the provider. Check that it is the real key, not placeholder text, "
                                   "and that it belongs to the provider you selected (LLM_PROVIDER).") from e
            reason = {503: "busy", 529: "busy", 404: "not available", 429: "rate limited or out of quota"}.get(status, "error")
            if status == 400 and "reasoning" in describe_error(e).lower():
                reason = "does not accept the reasoning setting"
            say(f"Skipping model {m}: {reason}")
            if m in _BAD:
                break  # nothing new left to try
            _BAD.add(m)
    if works_slowly:
        dt, best = min(works_slowly)
        _BAD.discard(best)
        say(f"Using the fastest working model: {best} ({dt:.1f} s)")
        return best
    return model_for(client)


def _openai_tools(tool_defs):
    return [{"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["input_schema"]}}
            for t in tool_defs]


def describe_error(e):
    """A readable one-line description of an API error: type, status, the address that was called and the server's reply."""
    resp = getattr(e, "response", None)
    url = getattr(getattr(resp, "request", None), "url", None) or getattr(getattr(e, "request", None), "url", None)
    body = getattr(e, "body", None)
    if not body and resp is not None:
        try:
            body = resp.text
        except Exception:
            body = None
    parts = [type(e).__name__, f"status={getattr(e, 'status_code', None)}"]
    if url:
        parts.append(f"url={url}")
    parts.append(f"reply={str(body or e)[:400]}")
    return " | ".join(parts)


def _call_id(call, i):
    return call.id or f"call_{i}"  # some providers return an empty id; the same rule is used for the matching tool result


def _extra_content(call):
    """Provider-specific data on a tool call that must be sent back unchanged. Gemini 3 puts a 'thought signature' here
    (extra_content.google.thought_signature) and rejects the next request with a 400 if it is missing."""
    ec = getattr(call, "extra_content", None)
    if ec is None:
        ec = (getattr(call, "model_extra", None) or {}).get("extra_content")
    return ec


def _assistant_dict(msg):
    d = {"role": "assistant", "content": msg.content or ""}
    if msg.tool_calls:
        calls = []
        for i, c in enumerate(msg.tool_calls):
            entry = {"id": _call_id(c, i), "type": "function",
                     "function": {"name": c.function.name, "arguments": c.function.arguments or "{}"}}
            ec = _extra_content(c)
            if ec:
                entry["extra_content"] = ec
            calls.append(entry)
        d["tool_calls"] = calls
    return d


def _args(call):
    try:
        a = json.loads(call.function.arguments or "{}")
        return a if isinstance(a, dict) else {}
    except ValueError:
        return {}


def chat(client, _deadline=None, **kw):
    """One model call, made robust:
    - rate limits (429) and server errors are retried after a wait;
    - a malformed tool call (open models emit one now and then) is retried at a higher temperature, because the same request at
      temperature 0 would produce the same broken output; if the model still fails (or does not exist for this account) it is marked bad
      and the next available model is used."""
    malformed_in_a_row = overloaded_in_a_row = 0
    for attempt in range(RETRIES + 1):
        if _deadline is not None and time.perf_counter() >= _deadline:
            raise TimeoutError("deadline reached before the model service answered")
        try:
            return client.chat.completions.create(**kw)
        except Exception as e:
            status, text = getattr(e, "status_code", None), describe_error(e)  # str(e) hides the message when the body is a JSON list (Gemini)
            low = text.lower()
            if status == 400 and "reasoning_effort" in kw and ("reasoning_effort" in low or ("reasoning" in low and any(
                    k in low for k in ("not supported", "unsupported", "invalid", "unknown", "unrecognized")))):
                kw.pop("reasoning_effort")  # this model does not take the setting: retry without it
                continue
            malformed = any(k in low for k in ("tool_use_failed", "tool call validation failed", "parsing failed", "failed to parse",
                                                "failed_generation", "could not be parsed"))
            missing_model = status == 404  # unknown model (or address): try the next model; the final error names the address
            overloaded = status in (503, 529) or any(k in low for k in ("high demand", "overloaded", "unavailable"))
            overloaded_in_a_row = overloaded_in_a_row + 1 if overloaded else 0
            if overloaded and overloaded_in_a_row >= 2 and not MODEL:  # this model is busy: try the next one instead of waiting on it
                _BAD.add(kw.get("model"))
                kw["model"], kw["temperature"], overloaded_in_a_row = model_for(client), 0, 0
            if status == 429 and any(k in low for k in ("tokens per day", "(tpd)", "requests per day", "(rpd)", "perday", "per day")):
                # the whole day's allowance for THIS model is gone: waiting is pointless, switch to another model
                if MODEL:
                    raise
                _BAD.add(kw.get("model"))
                nxt = model_for(client)
                if nxt in _BAD:
                    raise RuntimeError("Every available model has used up its daily token limit on this account. "
                                       "Try again later, or use another provider (LLM_BASE_URL / LLM_API_KEY).") from e
                kw["model"], kw["temperature"], malformed_in_a_row = nxt, 0, 0
                continue
            if missing_model or (malformed and malformed_in_a_row >= len(MALFORMED_TEMPS)):
                if not MODEL:
                    _BAD.add(kw.get("model"))
                    hint = re.search(r"use models/([\w.\-]+)", text) if missing_model else None  # e.g. "no longer available ... use models/gemini-3.8-flash"
                    kw["model"] = hint.group(1) if hint and hint.group(1) not in _BAD else model_for(client)
                kw["temperature"] = 0
                malformed_in_a_row = 0
            elif malformed:
                kw["temperature"] = MALFORMED_TEMPS[malformed_in_a_row]
                malformed_in_a_row += 1
            elif not (status in (429, 500, 502, 503, 504) or "Connection" in type(e).__name__ or "Timeout" in type(e).__name__):
                raise
            if attempt == RETRIES:
                raise
            wait = 0.5 if malformed else min(BACKOFF * 2 ** attempt, 30)
            if _deadline is not None and time.perf_counter() + wait >= _deadline:
                raise TimeoutError("deadline reached while waiting for the model service (rate limited or slow)") from e
            time.sleep(wait)


def _start(query, docs, index):
    """Tools, documents shown, retrieved text and the user message for the first model call."""
    use_rag = index is not None
    tools = _openai_tools([t for t in TOOL_DEFS if t["name"] in ("calculate", "submit_answer")
                           or (t["name"] == "search_policy" and use_rag)
                           or (t["name"] in BACKEND_TOOLS and hasattr(tools_stub, t["name"]))])
    seen = set() if use_rag else set(docs)  # documents whose text the model has actually been shown
    contexts, user_text = [], query
    if use_rag:
        res = index.search(query, TOP_K, SEARCH_METHOD)
        seen |= {r["document"] for r in res["results"]}
        ctx = retrieval.render_context(res)
        contexts.append(ctx)
        user_text = f"{query}\n\n---\nRETRIEVED POLICY EXCERPTS (automatic search on the question; match strength: {res['match']})\n{ctx}"
    return tools, seen, contexts, user_text


def run_agent(client, query, docs, system, index=None, deadline=None):
    use_rag = index is not None
    t0 = time.perf_counter()
    tools, seen, contexts, user_text = _start(query, docs, index)
    retrieval_s = time.perf_counter() - t0
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user_text}]
    calls, nudged = [], False
    tm = {"retrieval_s": retrieval_s, "llm_s": 0.0, "tool_s": 0.0, "llm_calls": 0, "first_response_s": None,
          "prompt_tokens": 0, "completion_tokens": 0}

    def trace():
        tm2 = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in tm.items()}
        tm2["total_s"] = round(time.perf_counter() - t0, 3)
        tm2["tool_calls"] = sum(1 for c in calls if c.name in BACKEND_TOOLS)
        LAST_TRACE.clear()
        LAST_TRACE.update({"contexts": contexts, "seen_docs": sorted(seen), "timing": tm2,
                           "tool_results": [{"tool": c.name, "result": c.result} for c in calls if c.executed and c.name in BACKEND_TOOLS]})

    for _ in range(MAX_TURNS):
        t1 = time.perf_counter()
        try:
            m = model_for(client)
            resp = chat(client, _deadline=deadline, model=m, temperature=0, max_tokens=1200, tools=tools, tool_choice="auto", messages=messages, **extra_args(m))
        except TimeoutError as e:
            trace()
            return {"query": query, "source": "none",
                    "answer": "The assistant is busy right now because the model service is slow or rate limited. Please try again in a minute.",
                    "confidence_or_reasoning": f"Stopped without an answer: {e}."}
        dt = time.perf_counter() - t1
        tm["llm_s"] += dt
        tm["llm_calls"] += 1
        if tm["first_response_s"] is None:
            tm["first_response_s"] = dt  # time until the model's first reply arrived (not streamed, so not a true TTFT)
        usage = getattr(resp, "usage", None)
        tm["prompt_tokens"] += getattr(usage, "prompt_tokens", 0) or 0
        tm["completion_tokens"] += getattr(usage, "completion_tokens", 0) or 0
        msg = resp.choices[0].message
        messages.append(_assistant_dict(msg))
        uses = msg.tool_calls or []
        if not uses:
            if nudged:
                break
            nudged = True
            messages.append({"role": "user", "content": "Please finish by calling submit_answer with your final answer."})
            continue
        final, others, pending = None, 0, []
        for i, c in enumerate(uses):
            name, args = c.function.name, _args(c)
            if name == "submit_answer":
                final = args
                pending.append((_call_id(c, i), None))
                continue
            others += 1
            t2 = time.perf_counter()
            if name == "search_policy" and use_rag:
                q = str(args.get("query", "")).strip()
                res = index.search(q, TOP_K, SEARCH_METHOD) if q else {"match": "weak", "results": []}
                seen |= {r["document"] for r in res["results"]}
                contexts.append(retrieval.render_context(res))
                out = {"match": res["match"], "excerpts": [{"document": r["document"], "text": r["text"]} for r in res["results"]]}
                calls.append(Call("search_policy", args, out, True))
            else:
                out = execute_tool(name, args, query, calls)
            tm["tool_s"] += time.perf_counter() - t2
            pending.append((_call_id(c, i), json.dumps(out, ensure_ascii=False)))
        if final is not None and others == 0:
            trace()
            return finalize(query, final, calls, seen, docs)
        for cid, content in pending:  # every tool call must be answered before the next model turn
            if content is None:
                content = "Not recorded yet: tool results arrived in the same turn. Read them, then call submit_answer again."
            messages.append({"role": "tool", "tool_call_id": cid, "content": content})
    trace()
    return {"query": query, "answer": "I could not complete this request. Please contact the admissions helpline.",
            "source": "none", "confidence_or_reasoning": "The assistant did not reach a final answer within the step limit."}


# ---------- entry point ----------
_STATE = {}


def make_client():
    cfg = provider_config()
    if not cfg:
        raise RuntimeError("No API key found. Set GROQ_API_KEY, ANTHROPIC_API_KEY, OPENAI_API_KEY, or LLM_API_KEY (+ LLM_BASE_URL).")
    name, base_url, key = cfg
    _PROVIDER[0] = name
    from openai import OpenAI  # every supported provider offers an OpenAI-compatible endpoint
    kw = {"api_key": key, "timeout": 60}
    if base_url:
        kw["base_url"] = base_url
    return OpenAI(**kw)


def _corpus(mode=None):
    mode = mode or CONTEXT_MODE
    if "docs" not in _STATE:
        _STATE["docs"] = load_docs()
        _STATE["index"] = retrieval.Index(_STATE["docs"])
    return _STATE["docs"], (_STATE["index"] if mode == "rag" else None)


def _client(client):
    if client is None:
        if "client" not in _STATE:
            _STATE["client"] = make_client()
        client = _STATE["client"]
    return client


def _offline_answer(query, docs, index):
    """The keyword-only answer (offline.py); also records what it saw for eval.py."""
    import offline
    res = offline.answer(query, docs, index)
    trace = res.pop("_trace", {})
    LAST_TRACE.clear()
    LAST_TRACE.update(trace)
    return res


def answer_query(query, client=None, docs=None, mode=None, deadline_s=None, fallback=False):
    """mode: "rag" (default), "full" (all documents in the prompt) or "offline" (keyword mode, no language model).
    With no API key at all the keyword mode is used automatically. deadline_s: stop and return a 'busy' answer instead of
    waiting longer than this many seconds (None = no limit). fallback=True: if the language model fails, answer in keyword mode."""
    mode = mode or CONTEXT_MODE
    if docs is None:
        docs, index = _corpus("rag" if mode == "offline" else mode)
        full_index = _STATE["index"]
    else:
        full_index = retrieval.Index(docs)
        index = full_index if mode == "rag" else None
    if mode == "offline" or (client is None and not provider_config()):
        return _offline_answer(query, docs, full_index)
    deadline = (time.perf_counter() + deadline_s) if deadline_s is not None else None
    try:
        return run_agent(_client(client), str(query), docs, build_system(docs, rag=index is not None), index, deadline)
    except Exception as e:
        if not fallback:
            raise
        res = _offline_answer(query, docs, full_index)
        res["confidence_or_reasoning"] += f" (The language model was unavailable: {type(e).__name__}.)"
        return res


def measure_ttft(query, client=None, mode=None):
    """True time to first token: stream the FIRST model call of this question and stop at the first piece of output
    (text or the start of a tool call). Costs one extra model call, so it is used by eval.py only. Returns seconds or None."""
    client = _client(client)
    docs, index = _corpus(mode)
    tools, _, _, user_text = _start(str(query), docs, index)
    messages = [{"role": "system", "content": build_system(docs, rag=index is not None)}, {"role": "user", "content": user_text}]
    t = time.perf_counter()
    stream = client.chat.completions.create(model=model_for(client), temperature=0, max_tokens=1200, tools=tools,
                                            tool_choice="auto", messages=messages, stream=True)
    try:
        for chunk in stream:
            d = chunk.choices[0].delta if getattr(chunk, "choices", None) else None
            if d is not None and (getattr(d, "content", None) or getattr(d, "tool_calls", None)):
                return time.perf_counter() - t
    finally:
        close = getattr(stream, "close", None)
        if close:
            close()
    return None

"""Hybrid retrieval over the policy documents (pure Python, no extra packages, no network, deterministic).

Strategy
1. CHUNKING: each document is cut into small overlapping windows of lines (3 lines, stride 2). Every chunk is indexed
   together with its document name and title, so "refund" finds the bullet lines of refund_withdrawal_policy.txt even
   when those lines do not repeat the word.
2. TWO RANKERS over the chunks:
   - BM25 on stemmed words (exact policy vocabulary, numbers, rare terms such as "caution" or "lateral").
   - TF-IDF cosine on character 3/4-grams (typos, plural/spelling variants such as instalment/installment).
3. QUERY EXPANSION: a small hand-written domain thesaurus adds the policy's own words (cancel -> withdraw,
   dorm -> hostel, cost -> fee) at a lower weight. The agent can also rewrite its own query through the search_policy tool.
4. FUSION: Reciprocal Rank Fusion of the rankers (rank based, so BM25 and cosine scores need no calibration).
   Optional third ranker: a document-level BM25 prior ("hybrid_doc"), kept only if it measurably helps.
5. CONTEXT BUILD: the top-k chunks are merged into contiguous spans per document, so the model sees coherent text.
6. MATCH STRENGTH: the share of query words found in the retrieved text; a low value is a hint that the policy
   may not contain the answer (used against hallucination).
"""
import math
import re
from collections import Counter

RRF_K = 10
WEAK_COVERAGE = 0.5
EXPANSION_WEIGHT = 0.7

STOP = set("""a an the is are was were be been am i me my we you your our of to in on at for from with and or if do does did can could
would should how what when where which who whom why will shall it its this that these those as by about any have has had not no yes
please there their them than then so such tell give want need get many much also into out up so just""".split())

# domain thesaurus (query side only): word in the question -> words the policy uses
SYNONYMS = {
    "cost": ["fee"], "price": ["fee"], "charge": ["fee"], "amount": ["fee"], "pay": ["fee"],
    "cancel": ["withdraw"], "quit": ["withdraw"], "drop": ["withdraw"], "leave": ["withdraw"],
    "dorm": ["hostel"], "accommodation": ["hostel"], "room": ["hostel"], "stay": ["hostel"], "mess": ["hostel"],
    "waiver": ["scholarship"], "discount": ["scholarship"], "concession": ["scholarship"], "merit": ["scholarship"],
    "deadline": ["close"], "last": ["close"], "start": ["commence"], "begin": ["commence"],
    "open": ["hour"], "timing": ["hour"], "phone": ["helpline"], "call": ["helpline"], "contact": ["helpline", "email"],
    "format": ["pdf"], "size": ["mb"], "upload": ["pdf"],
    "eligible": ["eligibility"], "qualify": ["eligibility"], "qualification": ["eligibility"], "criteria": ["eligibility"],
    "installment": ["instalment"], "emi": ["instalment"], "semester": ["instalment"],
    "abroad": ["international"], "foreign": ["international"], "visa": ["international"],
    "diploma": ["lateral"], "bank": ["loan"], "loan": ["education"],
    "late": ["late fee"], "penalty": ["late fee"], "fine": ["late fee"],
    "step": ["process"],
    "ac": ["air conditioned"],
    "slot": ["counselling"], "appointment": ["counselling"], "session": ["counselling"],
}


def _norm(text):
    return re.sub(r"(?<=\d),(?=\d)", "", text.lower())  # 1,20,000 -> 120000


def stem(w):
    if len(w) > 4:
        if w.endswith("ies"):
            return w[:-3] + "y"
        if w.endswith(("sses", "shes", "ches", "xes")):
            w = w[:-2]
        elif w.endswith("ing") and len(w) > 5:
            w = w[:-3]
        elif w.endswith("ed") and len(w) > 4:
            w = w[:-2]
        elif w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        if len(w) > 4 and w.endswith("e"):
            w = w[:-1]
    elif len(w) == 4 and w.endswith("s") and not w.endswith("ss"):
        w = w[:-1]  # short plurals too: fees -> fee, days -> day
    return w


def tokens(text):
    return [stem(w) for w in re.findall(r"[a-z0-9]+", _norm(text)) if w not in STOP]


def expansions(query, qtokens):
    extra = []
    for t in qtokens:
        for phrase in SYNONYMS.get(t, []):
            extra += tokens(phrase)
    q = _norm(query)
    if "money back" in q or "reimburse" in q:
        extra.append("refund")
    return [e for e in dict.fromkeys(extra) if e not in qtokens]


class Chunk:
    def __init__(self, doc, title, start, end, lines):
        self.doc, self.title, self.start, self.end, self.lines = doc, title, start, end, lines
        self.text = "\n".join(lines)
        name_words = doc.replace(".txt", "").replace("_", " ")
        self.tokens = tokens(f"{name_words} {title} {self.text}")


def make_chunks(docs, window=3, stride=2):
    chunks = []
    for name, text in docs.items():
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        if not lines:
            continue
        title, body = lines[0], (lines[1:] or lines)
        i = 0
        while True:
            seg = body[i:i + window]
            chunks.append(Chunk(name, title, i, i + len(seg), seg))
            if i + window >= len(body):
                break
            i += stride
    return chunks


class _BM25:
    def __init__(self, docs_tokens, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(t) for t in docs_tokens]
        self.len = [len(t) for t in docs_tokens]
        n = len(docs_tokens)
        self.avg = (sum(self.len) / n) if n else 1
        df = Counter()
        for c in self.tf:
            df.update(c.keys())
        self.idf = {w: math.log(1 + (n - d + 0.5) / (d + 0.5)) for w, d in df.items()}

    def scores(self, weights):
        out = []
        for i, c in enumerate(self.tf):
            s = 0.0
            for w, wt in weights.items():
                f = c.get(w, 0)
                if f:
                    s += wt * self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
            out.append(s)
        return out


def _grams(tok):
    s = f"#{tok}#"
    return [s[i:i + n] for n in (3, 4) for i in range(len(s) - n + 1)]


class _NGram:
    def __init__(self, docs_tokens):
        raw = [Counter(g for t in toks for g in _grams(t)) for toks in docs_tokens]
        n = len(raw)
        df = Counter()
        for c in raw:
            df.update(c.keys())
        self.idf = {g: math.log((n + 1) / (d + 1)) + 1 for g, d in df.items()}
        self.vecs = [self._vec(c) for c in raw]

    def _vec(self, counts, weights=None):
        v = {g: (1 + math.log(c)) * self.idf.get(g, 1.0) * (weights.get(g, 1.0) if weights else 1.0) for g, c in counts.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {g: x / norm for g, x in v.items()}

    def scores(self, weights):
        counts, gw = Counter(), {}
        for tok, wt in weights.items():
            for g in _grams(tok):
                counts[g] += 1
                gw[g] = max(gw.get(g, 0), wt)
        q = self._vec(counts, gw)
        return [sum(w * v.get(g, 0.0) for g, w in q.items()) for v in self.vecs]


class Index:
    def __init__(self, docs, window=3, stride=2):
        self.chunks = make_chunks(docs, window, stride)
        toks = [c.tokens for c in self.chunks]
        self.bm = _BM25(toks)
        self.ng = _NGram(toks)
        names = list(dict.fromkeys(c.doc for c in self.chunks))
        doc_tokens = [[t for c in self.chunks if c.doc == n for t in c.tokens] for n in names]
        self.doc_bm = _BM25(doc_tokens)
        self.doc_index = {n: i for i, n in enumerate(names)}
        self.vocab = {t for ts in toks for t in ts}

    def rank(self, query, method="hybrid"):
        """All chunks ordered best first, as (chunk, fused_score). Methods: bm25 | ngram | hybrid | hybrid_doc."""
        qt = tokens(query)
        weights = {t: 1.0 for t in qt}
        for e in expansions(query, qt):
            weights.setdefault(e, EXPANSION_WEIGHT)
        lists = []
        if method in ("bm25", "hybrid", "hybrid_doc"):
            lists.append((1.0, self.bm.scores(weights)))
        if method in ("ngram", "hybrid", "hybrid_doc"):
            lists.append((1.0, self.ng.scores(weights)))
        if method == "hybrid_doc":
            ds = self.doc_bm.scores(weights)
            lists.append((0.5, [ds[self.doc_index[c.doc]] for c in self.chunks]))
        fused = [0.0] * len(self.chunks)
        for w, sc in lists:
            order = [i for i in sorted(range(len(sc)), key=lambda i: -sc[i]) if sc[i] > 0]
            for r, i in enumerate(order):
                fused[i] += w / (RRF_K + r + 1)
        order = [i for i in sorted(range(len(fused)), key=lambda i: (-fused[i], i)) if fused[i] > 0]
        return [(self.chunks[i], fused[i]) for i in order]

    def search(self, query, k=4, method="hybrid"):
        ranked = self.rank(query, method)[:k]
        spans = {}
        for c, s in ranked:
            spans.setdefault(c.doc, []).append((c.start, c.end, c.title, s))
        results = []
        for doc, items in spans.items():
            items.sort()
            merged = []
            for st, en, title, s in items:
                if merged and st <= merged[-1][1]:
                    merged[-1] = (merged[-1][0], max(merged[-1][1], en), title, max(merged[-1][3], s))
                else:
                    merged.append((st, en, title, s))
            lines_by_doc = next(c for c in self.chunks if c.doc == doc)
            all_lines = self._lines(doc)
            for st, en, title, s in merged:
                results.append({"document": doc, "title": title, "text": "\n".join(all_lines[st:en]), "score": round(s, 4)})
        results.sort(key=lambda r: -r["score"])
        coverage = self.coverage(query, results)
        return {"match": "weak" if coverage < WEAK_COVERAGE else "strong", "coverage": round(coverage, 2),
                "results": results, "ranked": [(c.doc, round(s, 4)) for c, s in ranked]}

    def coverage(self, query, results):
        """Share of the question's information-carrying words found in the retrieved text (0 to 1).
        Words are weighted by rarity (IDF); a word the policies never use counts as the rarest word; a word counts as
        found if it, or a thesaurus synonym of it, appears in the retrieved text."""
        qset = set(tokens(query))
        if not qset:
            return 1.0
        got = {t for r in results for t in tokens(r["title"] + " " + r["text"])}
        max_idf = max(self.bm.idf.values())
        num = den = 0.0
        for t in qset:
            w = self.bm.idf.get(t, max_idf)
            den += w
            if t in got or any(e in got for e in expansions(query, [t])):
                num += w
        return num / den if den else 1.0

    def _lines(self, doc):
        cache = self.__dict__.setdefault("_line_cache", {})
        if doc not in cache:
            lines = []
            for c in self.chunks:
                if c.doc == doc:
                    for off, l in enumerate(c.lines):
                        idx = c.start + off
                        while len(lines) <= idx:
                            lines.append("")
                        lines[idx] = l
            cache[doc] = lines
        return cache[doc]


def render_context(res):
    if not res["results"]:
        return "(no policy excerpt matched the search)"
    return "\n\n".join(f"[{r['document']}] {r['title']}\n{r['text']}" for r in res["results"])

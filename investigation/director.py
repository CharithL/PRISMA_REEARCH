"""Evidence-first investigations with resumable local snapshots."""

import hashlib
import json
import re
import sqlite3
import uuid
from contextlib import closing
from pathlib import Path

from . import sources
from .documents import passages, prioritize, terms
from .review import connect, panel

EXTRACT = """Extract at most three relevant atomic findings. Include caveats. Return
{"claims":[{"claim":"...", "passage":0, "quote":"exact contiguous evidence including numbers"}]}.
Use zero-based passage indices. Omit claims lacking direct evidence."""
REVIEW = """Independently check whether the quotation, in context, entails the entire claim,
including direction, population, causal language and numbers. Reject unsupported generalizations.
Return {"supported":true or false,"reason":"..."}."""
PLAN = """Compare the accepted findings and challenge conclusions. Identify unresolved gaps,
alternative explanations, inconsistent findings and possible shared datasets. Choose a targeted
new academic search to resolve the most important gap. Return {"query":"...", "gap":"...",
"key_findings":["C1"],"conflicts":[["C1","C2"]], "sufficient":false}. Use only existing claim IDs. Set sufficient
true only when the question is covered with no material gaps."""
NUM = re.compile(r"(?<!\w)[+−-]?\d+(?:[.,]\d+)*%?")


def verify(candidate, chunks, ask):
    i = candidate["passage"]
    if type(i) != int or not 0 <= i < len(chunks):
        raise ValueError("Invalid passage")
    chunk = chunks[i]
    claim, quote = candidate["claim"], candidate["quote"]
    if (
        not isinstance(claim, str)
        or not claim.strip()
        or not isinstance(quote, str)
        or len(quote.strip()) < 12
    ):
        raise ValueError("Invalid claim or quote")
    offset = chunk["text"].find(quote)
    if offset < 0:
        raise ValueError("Quote missing")
    if not set(NUM.findall(claim)) <= set(NUM.findall(quote)):
        raise ValueError("Number mismatch")
    # Avoid adding subjects absent from the quotation. Preserve the exact
    # statement when a proposed paraphrase introduces several new terms.
    novel = terms(claim) - terms(quote)
    if len(novel) >= 2:
        claim = quote
    check = ask(
        REVIEW, {"claim": claim, "quote": quote, "context": chunk["text"]}, review=True
    )
    if check.get("supported") is not True:
        raise ValueError("Review rejected: " + str(check.get("reason", ""))[:500])
    return {
        "claim": claim,
        "quote": quote,
        "section": chunk["section"],
        "heading": chunk["heading"],
        "offset": chunk["start"] + offset,
        "review": str(check.get("reason", "")),
    }


class Archive:
    def __init__(self, path=".cache/investigations.sqlite"):
        self.path = Path(path)
        self.path.parent.mkdir(exist_ok=True, parents=True)
        with closing(sqlite3.connect(self.path)) as db:
            db.executescript("""
            CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY, snapshot TEXT);
            CREATE TABLE IF NOT EXISTS edges(run TEXT, origin TEXT, relation TEXT, target TEXT,
                PRIMARY KEY(run, origin, relation, target));
            CREATE INDEX IF NOT EXISTS neighbors ON edges(origin, relation);
            """)

    def save(self, s):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "INSERT OR REPLACE INTO runs VALUES(?,?)", (s["id"], json.dumps(s))
            )
            db.execute("DELETE FROM edges WHERE run=?", (s["id"],))
            db.executemany(
                "INSERT OR IGNORE INTO edges VALUES(?,?,?,?)",
                [(s["id"], *e) for e in s["edges"]],
            )

    def load(self, key):
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT snapshot FROM runs WHERE id=?", (key,)).fetchone()
        if not row:
            raise KeyError(key)
        return json.loads(row[0])


def identity(doc):
    doi = re.sub(
        r"^https?://(dx\.)?doi.org/", "", (doc.get("doi") or "").strip().lower()
    )
    return doi or doc.get("url") or hashlib.sha256(doc["title"].encode()).hexdigest()


def run(
    question,
    rounds=2,
    width=3,
    *,
    archive=None,
    resume=None,
    redirect=None,
    seeds=(),
    web=False,
    extended=False,
    refresh=False,
    uploads=(),
    cancelled=lambda: False,
    ask=sources.model,
    search=sources.discover,
    read=sources.read,
    progress=lambda msg: None,
):
    if (
        not 1 <= rounds <= 8
        or not 1 <= width <= 10
        or not 0 < len(question.strip()) <= 1000
    ):
        raise ValueError("Invalid budget or question")
    archive = archive or Archive()
    s = (
        archive.load(resume)
        if resume
        else {
            "id": uuid.uuid4().hex,
            "question": question,
            "documents": {},
            "claims": {},
            "edges": [],
            "rounds": [],
            "next_query": question,
        }
    )
    if s.get("study"):
        raise ValueError("Strict studies are immutable. Start a new study to update.")
    if question != s["question"]:
        raise ValueError("Question differs from saved run")
    if redirect and redirect.strip():
        s["next_query"] = redirect.strip()[:500]
    s["status"] = "budget exhausted"
    if refresh:
        s["next_query"] = question
    for step in range(rounds):
        if cancelled():
            s["status"] = "cancelled"
            break
        query = s["next_query"]
        if not query or (
            not (refresh and step == 0) and query in [r["query"] for r in s["rounds"]]
        ):
            s["status"] = "no new search proposed"
            break
        progress("Searching for " + query)
        docs, errors = search(query, web)
        if seeds:
            docs = docs + [
                {
                    k: row.get(k) or ""
                    for k in (
                        "title",
                        "abstract",
                        "year",
                        "url",
                        "doi",
                        "pmcid",
                        "source",
                        "flagged",
                    )
                }
                for row in seeds
                if row.get("title")
            ]
            seeds = ()
        log = {
            "query": query,
            "errors": errors,
            "found": len(docs),
            "rejected": [],
            "leads": [],
            "excluded": [],
        }
        s["rounds"].append(log)
        choices = {}
        for doc in docs:
            key = identity(doc)
            if doc.get("flagged"):
                log["excluded"].append(key)
            elif doc.get("source") == "Web lead":
                log["leads"].append(
                    {k: doc.get(k, "") for k in ("title", "url", "abstract")}
                )
            elif key not in s["documents"] and (
                key not in choices
                or (not choices[key].get("pmcid") and doc.get("pmcid"))
            ):
                choices[key] = doc
        for excluded in log["excluded"]:
            choices.pop(excluded, None)
            if excluded in s["documents"]:
                s.setdefault("sequence", len(s["claims"]))
                s["documents"][excluded]["flagged"] = True
                for cid, item in list(s["claims"].items()):
                    if item["source"] == excluded:
                        del s["claims"][cid]
                        node = s["id"] + "/" + cid
                        s["edges"] = [e for e in s["edges"] if node not in e]
                        s["highlights"] = [
                            k for k in s.get("highlights", []) if k != cid
                        ]
        log["new_sources"] = []
        s.setdefault("sequence", len(s["claims"]))
        queue = [u for u in uploads if identity(u) not in s["documents"]][:width]
        queue.extend(
            prioritize(
                list(choices.values()), question + " " + query, width - len(queue)
            )
        )
        for doc in queue:
            if cancelled():
                break
            key = identity(doc)
            progress("Reading " + doc["title"][:100])
            try:
                if not doc.get("sections"):
                    read(doc)
            except sources.PROVIDER_ERRORS as exc:
                errors.append(f"{key} full text: {type(exc).__name__}")
            doc["sections"] = [list(pair) for pair in doc.get("sections", [])]
            log["new_sources"].append(key)
            s["documents"][key] = doc
            s["edges"].append([s["id"], "READ", key])
            chunks = passages(doc, question + " " + query)
            if not chunks:
                errors.append(f"{key}: no passages")
                continue
            try:
                found = ask(EXTRACT, {"question": question, "passages": chunks}).get(
                    "claims"
                )
                if not isinstance(found, list):
                    raise TypeError()
            except sources.PROVIDER_ERRORS as exc:
                errors.append(f"{key} extraction: {type(exc).__name__}")
                continue
            for candidate in found[:3]:
                try:
                    item = verify(candidate, chunks, ask)
                except sources.PROVIDER_ERRORS as exc:
                    log["rejected"].append(
                        {
                            "source": key,
                            "reason": str(exc)[:500]
                            if type(exc) == ValueError
                            else type(exc).__name__,
                        }
                    )
                    continue
                s["sequence"] = s.get("sequence", len(s["claims"])) + 1
                cid = "C" + str(s["sequence"])
                s["claims"][cid] = dict(item, source=key)
                s["edges"].append([key, "SUPPORTS", s["id"] + "/" + cid])
        if cancelled():
            s["status"] = "cancelled"
            break
        if extended:
            progress("Reviewing methods, replication and novelty")
            connect(s)
            log["reviews"] = panel(s, ask, log)
        progress("Checking gaps and planning the next search")
        claims = {k: v["claim"] for k, v in s["claims"].items()}
        try:
            plan = ask(
                PLAN,
                {
                    "question": question,
                    "claims": claims,
                    "critiques": log.get("reviews", {}),
                    "previous": [r["query"] for r in s["rounds"]],
                    "leads": [d["title"] for d in log["leads"]],
                },
                review=True,
            )
            log["gap"] = str(plan.get("gap", ""))
            highlights = plan.get("key_findings", [])
            if isinstance(highlights, list):
                s["highlights"] = list(
                    dict.fromkeys(
                        k for k in highlights if isinstance(k, str) and k in claims
                    )
                )[:5]
            for pair in plan.get("conflicts", []):
                if (
                    isinstance(pair, list)
                    and len(pair) == 2
                    and all(isinstance(c, str) and c in claims for c in pair)
                    and pair[0] != pair[1]
                ):
                    edge = [
                        s["id"] + "/" + pair[0],
                        "POSSIBLE_CONFLICT",
                        s["id"] + "/" + pair[1],
                    ]
                    if edge not in s["edges"]:
                        s["edges"].append(edge)
            next_query = plan.get("query")
            s["next_query"] = (
                next_query.strip()[:500] if isinstance(next_query, str) else ""
            )
            if extended and (
                s["next_query"] in ("", "...", "keywords")
                or s["next_query"].casefold()
                in {r["query"].casefold() for r in s["rounds"]}
            ):
                s["next_query"] = next(
                    (
                        n["search"]
                        for n in log["reviews"].values()
                        if len(n["search"]) >= 8
                        and n["search"] != "keywords"
                        and n["search"].strip().casefold()
                        not in {r["query"].casefold() for r in s["rounds"]}
                    ),
                    question[:420] + " replication study",
                )
            if (
                plan.get("sufficient") is True
                and len({v["source"] for v in s["claims"].values()}) >= 2
                and not plan.get("conflicts")
                and not any(edge[1] == "POSSIBLE_CONFLICT" for edge in s["edges"])
                and not any(r["errors"] for r in s["rounds"])
            ):
                s["status"] = "model judged sufficient"
        except sources.PROVIDER_ERRORS as exc:
            errors.append("Planning: " + type(exc).__name__)
            s["status"] = "planning unavailable"
        archive.save(s)
        if s["status"] != "budget exhausted":
            break
    if not s["claims"] and s["status"] != "cancelled":
        s["status"] = "insufficient evidence"
    archive.save(s)
    return s


def report(s):
    lines = [
        s["question"],
        s["status"],
        "Model-reviewed findings. Check original sources before use.",
    ]
    if s.get("study"):
        study = s["study"]
        lines.extend(
            [
                f"Screened {study['model_screened']} abstracts. Reviewed {len(study['deep_review'])} in depth, including {study['full_text']} full texts.",
                "Screening labels are uncalibrated predictions. The deep-review subset is ranked, not representative.",
                "Category counts: " + json.dumps(study["categories"]),
                "Eligibility proposal: " + study["protocol"]["inclusion"],
                "Bias to examine: " + study["protocol"]["bias"],
            ]
        )
        if s.get("summary"):
            lines.extend(
                [
                    "",
                    "Model synthesis [" + ", ".join(s["highlights"]) + "]",
                    s["summary"],
                ]
            )
        lines.append("Synthesis audit: " + s["summary_review"]["reason"])
    if s.get("highlights"):
        lines.extend(["", "Key findings"])
        lines.extend(f"[{cid}] {s['claims'][cid]['claim']}" for cid in s["highlights"])
    for a, relation, b in s.get("edges", []):
        if relation == "POSSIBLE_CONFLICT":
            lines.append(
                f"Possible conflict between {a.split('/')[-1]} and {b.split('/')[-1]}"
            )
    for cid, c in s["claims"].items():
        d = s["documents"][c["source"]]
        lines.extend(
            [
                "",
                f"[{cid}] {c['claim']}",
                f"“{c['quote']}”",
                f"{d['title']} • {c['heading']} • offset {c['offset']}",
                d.get("url", ""),
            ]
        )
    for r in s["rounds"]:
        for role, note in r.get("reviews", {}).items():
            lines.append(
                f"Reviewer hypothesis • {role} ({', '.join(note['ids'])}): {note['note']}"
            )
        lines.extend(
            [
                "",
                "Search: " + r["query"],
                "Unverified reviewer notes: " + r.get("gap", ""),
                *r["errors"],
            ]
        )
    return "\n".join(lines)

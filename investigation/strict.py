"""An auditable, fail-closed study with no heuristic model substitutions."""

import argparse
import json
import math
import os
from collections import Counter
from pathlib import Path

from . import sources
from .benchmark import audit
from .corpus import DEFAULT, LABELS, PROMPT, QUESTION, digest, screen
from .director import Archive, report
from .review import ROLES
from .semantic import Encoder, index, neighbors, relevance


def checked_rows(folder, papers):
    rows = []
    signature = None
    seen = set()
    for i, p in enumerate(papers):
        row = json.loads((folder / "decisions" / f"{i:05}.json").read_text())
        if signature is None:
            signature = digest(
                [row["model"], row["tokenizer"], QUESTION, PROMPT, LABELS, papers]
            )
        logits = row["logits"]
        if (
            row["signature"] != signature
            or row["doi"] != p["doi"]
            or p["doi"] in seen
            or row["tokens"] < 1
            or set(logits) != set(LABELS)
            or not all(math.isfinite(v) for v in logits.values())
            or row["label"] != max(logits, key=logits.get)
        ):
            raise ValueError(f"Inconsistent model decision for record {i}")
        seen.add(p["doi"])
        rows.append(row)
    if not rows:
        raise ValueError("Empty study")
    return rows


class Calls:
    """Memoize only validated LLM outputs. Never convert model errors to defaults."""

    def __init__(self, folder, ask=sources.model):
        self.folder = folder / "inference"
        self.folder.mkdir(exist_ok=True)
        self.ask = ask
        self.log = []

    def __call__(self, stage, instruction, payload, validate, review=False):
        prefix = "REVIEW_" if review and os.getenv("REVIEW_MODEL") else "RESEARCH_"
        model = os.getenv(prefix + "MODEL", "llama3.1")
        path_override = os.getenv("STUDY_GGUF")
        if path_override:
            model = Path(path_override).name
        key = digest([model, os.getenv(prefix + "URL"), stage, instruction, payload])
        path = self.folder / (key + ".json")
        print(stage, flush=True)
        if path.exists():
            reply = json.loads(path.read_text())
            if not validate(reply):
                raise ValueError("Invalid cached answer")
        else:
            for attempt in range(3):
                prompt = (
                    instruction
                    if not attempt
                    else instruction
                    + " Check every required JSON field, its type and its permitted values."
                )
                if path_override:
                    from .structured import local

                    reply = local(path_override, stage, prompt, payload)
                else:
                    reply = self.ask(prompt, payload, review=review)
                if isinstance(reply, dict) and validate(reply):
                    break
            else:
                raise ValueError("Invalid model response for " + stage)
            path.write_text(json.dumps(reply))
        self.log.append({"stage": stage, "model": model, "key": key, "response": reply})
        return reply


def plan(call):
    return call(
        "Protocol",
        "Design a literature review. Return JSON with two string fields: inclusion (specific eligibility criteria) and bias (a major bias to check).",
        {"question": QUESTION, "query": DEFAULT},
        lambda x: all(
            isinstance(x.get(k), str) and len(x[k]) > 10 for k in ("inclusion", "bias")
        ),
    )


def evidence(call, state, selected):
    for p, options in selected:
        doi = p["doi"]
        numbered = {str(i + 1): row["text"] for i, row in enumerate(options)}
        prompt = (
            "Choose one sentence that reports an actual result addressing the question. "
            "Return JSON with sentence (integer number, 0 if none) and relationship "
            "(one of association, causal_claim, descriptive, none). Only use causal_claim for explicit causal language."
        )
        option_count = len(options)
        choice = call(
            "Extract " + doi,
            prompt,
            {"question": QUESTION, "sentences": numbered},
            lambda x, n=option_count: (
                type(x.get("sentence")) is int
                and 0 <= x["sentence"] <= n
                and x.get("relationship")
                in ("association", "causal_claim", "descriptive", "none")
            ),
        )
        if not choice["sentence"] or choice["relationship"] == "none":
            continue
        opt = options[choice["sentence"] - 1]
        text = opt["text"]
        section = opt.get("section", 0)
        heading, body = p["sections"][section]
        if not body.startswith(text, opt["offset"]):
            raise ValueError("Broken evidence pointer")
        check = call(
            "Verify " + doi,
            "Review this candidate in context. Is it an observed result relevant to the question, not a goal or hypothesis? Is causal inference warranted? Return JSON with relevant (boolean), causal (boolean), reason (string).",
            {
                "question": QUESTION,
                "candidate": text,
                "context": body[
                    max(0, opt["offset"] - 300) : opt["offset"] + len(text) + 300
                ],
            },
            lambda x: (
                all(type(x.get(k)) is bool for k in ("relevant", "causal"))
                and isinstance(x.get("reason"), str)
                and bool(x["reason"])
            ),
            True,
        )
        if not check["relevant"]:
            continue
        cid = "C" + str(len(state["claims"]) + 1)
        node = state["id"] + "/" + cid
        state["claims"][cid] = {
            "claim": text,
            "quote": text,
            "offset": opt["offset"],
            "section": section,
            "heading": heading,
            "source": doi,
            "review": check["reason"],
            "relationship": choice["relationship"],
        }
        state["edges"].append([doi, "SUPPORTS", node])
        if choice["relationship"] == "causal_claim":
            relation = "CAUSAL_HYPOTHESIS" if check["causal"] else "CAUSALITY_DISPUTED"
            state["edges"].append([node, relation, "outcome:worker productivity"])
    if not state["claims"]:
        raise RuntimeError("No verified evidence. Increase the deep-review budget.")


def synthesize(call, state):
    claims = {cid: item["quote"] for cid, item in state["claims"].items()}
    log = state["rounds"][0]
    log["reviews"] = {}
    for role, task in ROLES.items():
        reply = call(
            role,
            task
            + " Return JSON with note (two concrete sentences) and search (a targeted search phrase).",
            {"question": QUESTION, "findings": claims},
            lambda x: (
                isinstance(x.get("note"), str)
                and len(x["note"]) >= 25
                and isinstance(x.get("search"), str)
                and len(x["search"]) >= 4
            ),
            True,
        )
        log["reviews"][role] = {**reply, "ids": list(claims)}
    decision = call(
        "Synthesis",
        "Synthesize the answer using only the supplied findings. State uncertainties. Return JSON with summary (string), ids (list of supporting claim IDs such as C1), and gap (string).",
        {"question": QUESTION, "findings": claims, "reviews": log["reviews"]},
        lambda x: (
            all(
                isinstance(x.get(k), str) and len(x[k]) >= 10
                for k in ("summary", "gap")
            )
            and isinstance(x.get("ids"), list)
            and bool(x["ids"])
            and all(isinstance(k, str) and k in claims for k in x["ids"])
        ),
    )
    log["gap"] = decision["gap"]
    state["highlights"] = decision["ids"]
    support = call(
        "Summary audit",
        "Does every factual claim in this summary follow from the cited evidence? Reject unsupported generalizations. Return JSON with supported (boolean) and reason (string).",
        {
            "summary": decision["summary"],
            "sources": {k: claims[k] for k in decision["ids"]},
        },
        lambda x: (
            type(x.get("supported")) is bool
            and isinstance(x.get("reason"), str)
            and len(x["reason"]) > 5
        ),
        True,
    )
    state["summary_review"] = support
    if support["supported"]:
        state["summary"] = decision["summary"]
    else:
        state["status"] = "summary rejected by reviewer"


def rank(papers, decisions, spans, reranked):
    # Pre-specified joint retrieval: model log-probability of A and MiniLM relevance.
    def score(i):
        logits = decisions[i]["logits"]
        best = max(logits.values())
        logp = (
            logits["A"]
            - best
            - math.log(sum(math.exp(v - best) for v in logits.values()))
        )
        return logp + spans[i][0]["score"] + float(reranked[i])

    return sorted(range(len(papers)), key=score, reverse=True)


def shortlist(folder, papers, order, spans, encoder, depth, fulltexts):
    if not 0 <= fulltexts <= depth <= len(papers):
        raise ValueError("Invalid review budget")
    selected = []
    failures = []
    covered = set()
    if fulltexts:
        from .semantic import passages_for

        qvec = encoder([QUESTION])[0]
        for i in order:
            p = papers[i]
            if not p["pmcid"]:
                continue
            cache = folder / (digest(p["doi"]) + ".json")
            try:
                if cache.exists():
                    p["sections"] = json.loads(cache.read_text())
                else:
                    record = p.copy()
                    sources.read(record)
                    if not record.get("full_text"):
                        raise ValueError("No full text")
                    p["sections"] = record["sections"]
                    cache.write_text(json.dumps(p["sections"]))
            except sources.PROVIDER_ERRORS as exc:
                failures.append({"doi": p["doi"], "error": type(exc).__name__})
                if len(failures) >= 10:
                    break
                continue
            p["full_text"] = True
            body = "\n".join(s for heading, s in p["sections"][1:])
            if not body.strip():
                raise ValueError("Empty XML body")
            # Retain the complete normalized body and map the chosen text back to its section.
            candidates, _ = passages_for(encoder, qvec, body)
            offsets = []
            start = 0
            for section, (_, text) in enumerate(p["sections"][1:], 1):
                for candidate in candidates:
                    local = candidate["offset"] - start
                    if local >= 0 and text.startswith(candidate["text"], local):
                        offsets.append(
                            {**candidate, "offset": local, "section": section}
                        )
                start += len(text) + 1
            if not offsets:
                raise ValueError("Full-text pointers failed")
            selected.append((p, offsets + spans[i]))
            covered.add(i)
            if len(selected) == fulltexts:
                break
        if len(selected) != fulltexts:
            raise RuntimeError("Full-text quota unmet")
    for i in order:
        if len(selected) >= depth:
            break
        if i not in covered:
            selected.append((papers[i], spans[i]))
    return selected, failures


def execute(folder, model, embedding, ranker, count=1001, depth=4, fulltexts=1):
    from .studio import bundle

    folder.mkdir(parents=True, exist_ok=True)
    call = Calls(folder)
    protocol = plan(call)
    screen(folder, model, count)
    corpus = json.loads((folder / "corpus.json").read_text())
    papers = corpus["papers"]
    rows = checked_rows(folder, papers)
    encoder = Encoder(embedding)
    spans, vectors = index(folder, encoder, QUESTION, papers)
    if len(spans) != count or len(vectors) != count:
        raise ValueError("Incomplete semantic coverage")
    graph = neighbors(papers, vectors)
    reranked, rank_signature = relevance(folder, ranker, papers, QUESTION)
    order = rank(papers, rows, spans, reranked)
    for p, score in zip(papers, reranked):
        p["relevance_logit"] = float(score)
    for p, row, matches in zip(papers, rows, spans):
        if not matches or not all(
            p["abstract"].startswith(m["text"], m["offset"]) for m in matches
        ):
            raise ValueError("Invalid abstract offsets")
        p["sections"] = [["Abstract", p["abstract"]]]
        p["screening"] = row
        p["retrieval"] = matches
    selected, failures = shortlist(
        folder, papers, order, spans, encoder, depth, fulltexts
    )
    key = digest([rows[0]["signature"], encoder.signature, depth, fulltexts, protocol])[
        :32
    ]
    log = {
        "query": corpus["query"],
        "found": corpus["counts"]["retrieved"],
        "errors": [],
        "rejected": [],
        "leads": [],
        "excluded": [],
        "new_sources": [p["doi"] for p in papers],
        "fulltext_misses": failures,
    }
    state = {
        "id": key,
        "question": QUESTION,
        "documents": {p["doi"]: p for p in papers},
        "claims": {},
        "edges": [],
        "rounds": [log],
        "next_query": "",
        "status": "completed within review budget",
    }
    state["study"] = {
        "counts": corpus["counts"],
        "model_screened": len(rows),
        "input_tokens": sum(r["tokens"] for r in rows),
        "categories": dict(Counter(r["label"] for r in rows)),
        "labels": LABELS,
        "protocol": protocol,
        "rank_signature": rank_signature,
        "semantic_model": encoder.signature,
        "screening_model": rows[0]["model"],
        "timestamp": corpus["timestamp"],
        "deep_review": [p["doi"] for p, opts in selected],
        "full_text": fulltexts,
        "nearest_neighbors": graph,
    }
    evidence(call, state, selected)
    synthesize(call, state)
    state["edges"].extend([[a["from"], "SEMANTIC_NEIGHBOR", a["to"]] for a in graph])
    state["edges"].extend([[key, "SCREENED", p["doi"]] for p in papers])
    state["study"]["inference"] = call.log
    state["study"]["audit"] = audit(state)
    if state["study"]["audit"]["broken_links"]:
        raise RuntimeError("Evidence audit failed")
    archive = Archive()
    archive.save(state)
    if archive.load(key) != json.loads(json.dumps(state)):
        raise RuntimeError("Persistence mismatch")
    (folder / "report.txt").write_text(report(state), encoding="utf8")
    (folder / "review.zip").write_bytes(bundle(state))
    print("Saved", key, state["status"], state["study"]["audit"], flush=True)
    return state


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("embedding", type=Path)
    parser.add_argument("ranker", type=Path)
    parser.add_argument("--count", type=int, default=1001)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--fulltexts", type=int, default=1)
    args = parser.parse_args()
    execute(
        args.folder,
        args.model,
        args.embedding,
        args.ranker,
        args.count,
        args.depth,
        args.fulltexts,
    )

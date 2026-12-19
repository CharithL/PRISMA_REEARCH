"""Role-specific critiques, evidence links and repeatable analysis checks."""

import math
from collections import Counter

from . import sources
from .analysis import pool
from .documents import terms

ROLES = {
    "Methods": "Identify potential bias or confounding. State what design information is missing.",
    "Replication": "Look for dependent samples and missing data. Suggest a falsification or replication check.",
    "Novelty": "Compare prior findings. Suggest an unexplored hypothesis and a prior-art search. Never assert originality.",
}


def valid_note(reply, evidence):
    if not isinstance(reply, dict):
        return False
    ids = reply.get("ids")
    return bool(
        isinstance(ids, list)
        and ids
        and all(isinstance(i, str) and i in evidence for i in ids)
        and isinstance(reply.get("note"), str)
        and len(reply["note"].strip()) >= 25
        and isinstance(reply.get("search", ""), str)
    )


def panel(state, ask, log):
    evidence = {
        cid: {k: c[k] for k in ("claim", "quote", "source")}
        for cid, c in list(state["claims"].items())[-12:]
    }
    if not evidence:
        return {}
    notes = {}
    for role, task in ROLES.items():
        try:
            reply = ask(
                task
                + " Cite only supplied IDs. Return a JSON object with note (a concrete critique in two sentences), search (a targeted search phrase), and ids (array of finding IDs).",
                {"question": state["question"], "findings": evidence},
                review=True,
            )
            if not valid_note(reply, evidence):
                # Pin the target on retry so the model need not reconstruct identifiers.
                cid = next(reversed(evidence))
                retry = ask(
                    task
                    + " Write a specific response about this one finding. Return JSON with two string fields: note (at least 25 characters) and search (suggested follow-up keywords).",
                    {"question": state["question"], "finding": evidence[cid]},
                    review=True,
                )
                reply = {**retry, "ids": [cid]}
                if not valid_note(reply, evidence):
                    raise ValueError("Invalid critique")
            ids = reply["ids"]
            notes[role] = {
                "note": reply["note"][:1500],
                "ids": ids,
                "search": str(reply.get("search", ""))[:200],
            }
        except sources.PROVIDER_ERRORS as exc:
            log["errors"].append(f"{role} review: {type(exc).__name__}")
    return notes


def connect(state):
    """Shared concepts and cosine similarity over title/abstract TF-IDF."""
    docs = {
        key: terms(d["title"] + " " + (d.get("abstract") or "")[:4000])
        for key, d in state["documents"].items()
    }
    counts = Counter(t for tokens in docs.values() for t in tokens)
    weights = {
        t: 1 + math.log((1 + len(docs)) / (1 + count)) for t, count in counts.items()
    }
    lengths = {
        k: math.sqrt(sum(weights[t] ** 2 for t in sorted(tokens))) or 1
        for k, tokens in docs.items()
    }
    edges = [e for e in state["edges"] if e[1] not in ("RELATED", "MENTIONS")]
    previous = []
    for key, tokens in docs.items():
        for concept in sorted(tokens & terms(state["question"]))[:8]:
            edges.append([key, "MENTIONS", "concept:" + concept])
        for other in previous:
            shared = tokens & docs[other]
            similarity = sum(weights[t] ** 2 for t in sorted(shared)) / (
                lengths[key] * lengths[other]
            )
            if len(shared) >= 3 and similarity >= 0.2:
                edges.append([key, "RELATED", other])
        previous.append(key)
    state["edges"] = edges


def replicate(rows, reported, tolerance):
    if not math.isfinite(reported) or not 0 <= tolerance <= 1e6:
        raise ValueError("Invalid reference or tolerance")
    result = pool(rows)
    delta = result["estimate"] - reported
    return {
        **result,
        "reported": reported,
        "difference": delta,
        "tolerance": tolerance,
        "within_tolerance": abs(delta) <= tolerance,
        "leave_one_out": [
            {
                "omitted": r["study"],
                "estimate": pool(rows[:i] + rows[i + 1 :])["estimate"],
            }
            for i, r in enumerate(rows)
        ]
        if 2 < len(rows) <= 200
        else [],
    }

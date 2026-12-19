"""Offline paired evaluation. Human labels are supplied separately from model output."""

import argparse
import json
from pathlib import Path
from statistics import mean


def audit(state):
    failures = []
    for cid, c in state["claims"].items():
        try:
            d = state["documents"][c["source"]]
            offset = c["offset"]
            section = c["section"]
            text = d["sections"][section][1]
            if (
                not c["quote"].strip()
                or offset < 0
                or section < 0
                or not text.startswith(c["quote"], offset)
                or d.get("flagged")
                or [c["source"], "SUPPORTS", state["id"] + "/" + cid]
                not in state["edges"]
            ):
                failures.append(cid)
        except (TypeError, IndexError, KeyError, AttributeError):
            failures.append(cid)
    return {"claims": len(state["claims"]), "broken_links": failures}


def compare(rows):
    groups = {}
    for r in rows:
        key = (r["question"], r["system"])
        if key in groups:
            raise ValueError("Duplicate system and question")
        judged = r["claims"]
        if not judged or not all(type(x) is bool for x in judged):
            raise ValueError("Provide human support labels")
        expected = set(r["expected"])
        if not expected:
            raise ValueError("Missing reference studies")
        if any(
            other["question"] == r["question"] and set(other["expected"]) != expected
            for other in rows
        ):
            raise ValueError("Reference studies differ")
        groups[key] = {
            "support": mean(judged),
            "recall": len(expected & set(r["retrieved"])) / len(expected),
            "seconds": float(r["seconds"]),
            "cost": float(r["cost"]),
        }
    systems = {s for q, s in groups}
    questions = {q for q, s in groups}
    if len(systems) < 2 or len(groups) != len(systems) * len(questions):
        raise ValueError("Unpaired results")
    return {
        s: {
            metric: mean(groups[q, s][metric] for q in questions)
            for metric in ("support", "recall", "seconds", "cost")
        }
        for s in systems
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=Path)
    data = json.loads(parser.parse_args().file.read_text(encoding="utf-8"))
    print(
        json.dumps(compare(data) if isinstance(data, list) else audit(data), indent=2)
    )

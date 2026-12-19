"""Rank by question coverage, then split sources into addressable passages."""

import re
from collections import Counter


def terms(text):
    return set(re.findall(r"\w{3,}", text.casefold())) - {
        "and",
        "for",
        "the",
        "with",
        "what",
        "are",
        "how",
        "does",
        "from",
        "that",
        "this",
        "study",
        "was",
        "were",
    }


def prioritize(papers, question, limit=100):
    target = terms(question)
    pool = []
    for p in papers:
        title = terms(p.get("title") or "")
        overlap = target & (title | terms(p.get("abstract") or ""))
        pool.append((p, overlap, len(title & target)))
    seen = Counter()
    chosen = []
    while pool and len(chosen) < limit:

        def score(row):
            p, match, title = row
            return (
                sum(1 / (1 + seen[t]) for t in sorted(match)),
                len(match),
                title,
                str(p.get("year") or ""),
                p.get("citation_count") or 0,
            )

        i = max(range(len(pool)), key=lambda i: score(pool[i]))
        p, match, _ = pool.pop(i)
        seen.update(match)
        chosen.append(p)
    return chosen


def passages(doc, question, limit=6):
    target = terms(question)
    options = []
    for index, (heading, body) in enumerate(doc["sections"]):
        for start in range(0, len(body), 1000):
            chunk = body[start : start + 1200]
            weight = len(terms(chunk) & target) + bool(
                re.search("result|method|table|fig|limitation", heading, re.IGNORECASE)
            )
            options.append((weight, index, start, heading, chunk))
    ranked = sorted(options, key=lambda x: -x[0])
    selected = []
    for unique in (True, False):
        for row in ranked:
            if len(selected) >= limit:
                break
            if row in selected or (unique and any(x[1] == row[1] for x in selected)):
                continue
            selected.append(row)
    return [
        {"section": i, "heading": h, "start": s, "text": t}
        for _, i, s, h, t in selected
    ]


def parse_article(xml, pmcid):
    from defusedxml import ElementTree

    root = ElementTree.fromstring(xml)

    if root.tag == "pmc-articleset" and len(root) == 1:
        root = root[0]

    def content(el):
        return " ".join("".join(el.itertext()).split())

    ids = [
        content(n).removeprefix("PMC")
        for n in root.findall("./front/article-meta/article-id")
        if n.get("pub-id-type") in ("pmc", "pmcid")
    ]
    if pmcid.removeprefix("PMC") not in ids:
        raise ValueError("PMC identity mismatch")
    sections = []

    def visit(node, heading):
        for child in node:
            if child.tag == "sec":
                visit(child, child.findtext("title") or heading)
            elif child.tag in ("p", "preformat"):
                sections.append((heading, content(child)))
            elif child.tag == "fig":
                sections.append(("Figure caption", content(child)))
            elif child.tag == "table-wrap":
                for row in child.iter("tr"):
                    sections.append(
                        (
                            "Table " + child.findtext("label", ""),
                            " | ".join(map(content, row)),
                        )
                    )
            elif child.tag != "title":
                visit(child, heading)

    body = root.find("body")
    if body is not None:
        visit(body, "Body")
    for floats in root.findall("floats-group"):
        visit(floats, "Figures and tables")
    return sections

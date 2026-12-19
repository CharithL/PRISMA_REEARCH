import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

from investigation.analysis import pool
from investigation.director import PLAN, REVIEW, Archive, report, run, verify
from investigation.documents import parse_article, prioritize

QUOTE = "The estimate was 15% in adults."
ITEM = {"quote": QUOTE, "claim": "The adult estimate was 15%.", "passage": 0}


def ask(prompt, data, review=False):
    if prompt == REVIEW:
        return {"supported": True, "reason": "Exact"}
    if prompt == PLAN:
        return {
            "query": "replication",
            "gap": "check",
            "conflicts": [["C1", "C2"]],
            "sufficient": False,
        }
    return {"claims": [ITEM, dict(ITEM, claim="Estimated 40%")]}


def search(query, web):
    doc = {
        "title": query,
        "url": query,
        "abstract": QUOTE,
        "sections": [("Abstract", QUOTE)],
    }
    return [doc, doc, dict(doc, url="web", source="Web lead")], []


class Tests(unittest.TestCase):
    def test_resume(self):
        with TemporaryDirectory() as folder:
            archive = Archive(folder + "/db")
            options = {
                "archive": archive,
                "ask": ask,
                "search": search,
                "read": lambda doc: None,
            }
            s = run("work", 1, **options)
            self.assertEqual(len(s["claims"]), 1)
            self.assertEqual(len(s["rounds"][0]["rejected"]), 1)
            t = run("work", 1, resume=s["id"], **options)
            self.assertEqual(t, archive.load(s["id"]))
            self.assertEqual(len(t["claims"]), 2)
            self.assertEqual(t["edges"][-1][1], "POSSIBLE_CONFLICT")
            self.assertIn(QUOTE, report(t))
            self.assertNotIn("40%", report(t))

    def test_failed_model(self):
        with TemporaryDirectory() as folder:
            s = run(
                "work",
                1,
                archive=Archive(folder + "/db"),
                ask=lambda *a, **kw: None,
                search=search,
                read=lambda d: None,
            )
            self.assertEqual(s["status"], "insufficient evidence")
            self.assertTrue(s["rounds"][0]["errors"])

    def test_verify(self):
        chunks = [{"text": QUOTE, "section": 0, "heading": "Methods", "start": 0}]
        for change in [
            {"quote": "A fabricated passage"},
            {"passage": -1},
            {"claim": "The result was -15%"},
        ]:
            with self.assertRaises(ValueError):
                verify(dict(ITEM, **change), chunks, ask)
        with self.assertRaises(ValueError):
            verify(ITEM, chunks, lambda *a, **kw: {"supported": "true"})

    def test_xml(self):
        xml = b'<article><front><article-meta><article-id pub-id-type="pmc">123</article-id></article-meta></front><body><sec><title>Methods</title><p>Test</p><table-wrap><tr><td>A</td><td>B</td></tr></table-wrap><fig><caption>Plot</caption></fig></sec></body></article>'
        sections = parse_article(xml, "PMC123")
        self.assertEqual(
            sections,
            [("Methods", "Test"), ("Table ", "A | B"), ("Figure caption", "Plot")],
        )
        with self.assertRaises(ValueError):
            parse_article(xml, "PMC124")

    def test_relevance(self):
        p = [{"title": "History", "citation_count": 1000}, {"title": "Remote work"}]
        self.assertEqual(prioritize(p, "Remote work", 1), p[1:])

    def test_pool(self):
        rows = [
            {"study": "A", "effect": 1, "se": 1},
            {"study": "B", "effect": 3, "se": 1},
        ]
        result = pool(rows)
        self.assertEqual(result["estimate"], 2)
        self.assertAlmostEqual(result["tau_squared"], 1)
        self.assertAlmostEqual(result["I_squared_percent"], 50)
        for bad in [rows[0], dict(rows[1], se=0), dict(rows[1], effect=float("nan"))]:
            with self.assertRaises(ValueError):
                pool([rows[0], bad])

    def test_routes(self):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from investigation.routes import router

        app = FastAPI()
        app.include_router(router)
        client = TestClient(app)
        self.assertEqual(
            client.post("/investigation?question=test&rounds=9").status_code, 422
        )
        self.assertEqual(
            client.post(
                "/investigation/pool",
                json=[{"study": x, "effect": 1, "se": 1} for x in "AB"],
            ).json()["estimate"],
            1,
        )
        with patch(
            "investigation.routes.run",
            return_value={
                "question": "test",
                "claims": {},
                "rounds": [],
                "status": "insufficient evidence",
            },
        ):
            self.assertEqual(
                client.post("/investigation?question=test").status_code, 200
            )

    def test_ncbi_fallback(self):
        from investigation.sources import read

        xml = b'<pmc-articleset><article><front><article-meta><article-id pub-id-type="pmcid">PMC123</article-id></article-meta></front><body><preformat>Body</preformat></body></article></pmc-articleset>'
        with patch("investigation.sources.get", side_effect=[ValueError(), xml]):
            doc = {"pmcid": "PMC123", "abstract": "Summary"}
            read(doc)
            self.assertEqual(doc["sections"][1][1], "Body")
            self.assertTrue(doc["full_text"])

    def test_flagged_duplicate(self):
        def flagged(query, web):
            docs, _ = search(query, web)
            return docs + [dict(docs[0], flagged=True)], []

        with TemporaryDirectory() as folder:
            s = run(
                "work",
                1,
                archive=Archive(folder + "/db"),
                ask=ask,
                search=flagged,
                read=lambda d: None,
            )
            self.assertFalse(s["claims"])

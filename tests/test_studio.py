import io
import unittest
import zipfile
from tempfile import TemporaryDirectory
from unittest.mock import patch

import fitz
from fastapi.testclient import TestClient

from investigation import intake, studio
from investigation.benchmark import audit, compare
from investigation.director import EXTRACT, PLAN, REVIEW, Archive, run
from investigation.review import replicate
from investigation.watch import refresh

TEXT = "Remote work reduced travel time by 20%."


def model(prompt, data, review=False):
    if prompt == EXTRACT:
        return {"claims": [{"claim": TEXT, "quote": TEXT, "passage": 0}]}
    if prompt == REVIEW:
        return {"supported": True}
    if prompt == PLAN:
        return {"key_findings": ["C1"], "query": "replication"}
    return {
        "note": "Check whether samples were independent.",
        "ids": ["C1"],
        "search": "travel replication",
    }


def search(q, web):
    return [
        {
            "title": "Remote work travel time",
            "url": "paper",
            "sections": [["Methods", TEXT]],
        }
    ], []


class Studio(unittest.TestCase):
    def test_refresh_removes_flagged_evidence(self):
        with TemporaryDirectory() as d:
            db = Archive(d + "/runs")
            s = run(
                "Remote work", 1, archive=db, extended=True, search=search, ask=model
            )
            self.assertEqual(len(s["rounds"][0]["reviews"]), 3)
            self.assertEqual(audit(s), {"claims": 1, "broken_links": []})
            self.assertIn("MENTIONS", [e[1] for e in s["edges"]])
            s["claims"]["C1"]["offset"] = 1
            self.assertEqual(audit(s)["broken_links"], ["C1"])

            def flagged(q, web):
                docs, _ = search(q, web)
                docs[0]["flagged"] = True
                return docs, []

            diff = refresh(s["id"], archive=db, ask=model, search=flagged)
            self.assertEqual(diff["claims_withdrawn"], ["C1"])
            state = db.load(s["id"])
            self.assertEqual(state["claims"], {})
            self.assertNotIn("SUPPORTS", [e[1] for e in state["edges"]])

    def test_cancel(self):
        with TemporaryDirectory() as d:
            s = run("work", archive=Archive(d + "/db"), cancelled=lambda: True)
            self.assertEqual(s["status"], "cancelled")

    def test_browser_boundaries(self):
        for url in [
            "https://www.who.int.evil.com",
            "https://www.who.int@localhost",
            "file:///etc",
            "https://localhost",
        ]:
            self.assertFalse(intake.allowed(url))
        html = (
            b"<main><a href='/study'>Travel</a><p>" + TEXT.encode() * 6 + b"</p></main>"
        )
        with patch("investigation.intake.sources.get", return_value=html):
            results = list(intake.browse("travel", [{"url": "https://www.who.int/"}]))
            self.assertEqual(results[1]["url"], "https://www.who.int/study")

    def test_pdf(self):
        with fitz.open() as doc:
            page = doc.new_page()
            page.insert_text((50, 50), TEXT)
            page.draw_rect((40, 60, 200, 100))
            raw = doc.tobytes()
        with patch("investigation.intake.vision", return_value="Interpretation"):
            item = intake.pdf(raw, True)
        self.assertEqual(item["sections"], [["Page 1", TEXT]])
        self.assertEqual(item["visual_notes"]["Page 1"], "Interpretation")

    def test_export(self):
        with TemporaryDirectory() as d:
            s = run("travel", 1, archive=Archive(d + "/db"), search=search, ask=model)
            s["documents"]["paper"]["title"] = "=bad()"
            with zipfile.ZipFile(io.BytesIO(studio.bundle(s))) as z:
                self.assertIn(b"'=bad()", z.read("sources.csv"))
                self.assertIn(TEXT.encode(), z.read("report.txt"))

    def test_app(self):
        client = TestClient(studio.app)
        self.assertIn("Research studio", client.get("/").text)
        self.assertEqual(client.post("/jobs").status_code, 403)
        self.assertEqual(
            client.post(
                "/jobs", headers={"x-studio": "1"}, data={"question": "q", "rounds": 9}
            ).status_code,
            422,
        )
        values = [{"study": k, "effect": v, "se": 1} for k, v in zip("abc", [1, 2, 3])]
        self.assertEqual(len(replicate(values, 2, 0)["leave_one_out"]), 3)
        out = client.post(
            "/replicate",
            headers={"x-studio": "1"},
            json={"rows": values, "reported": 2, "tolerance": 0},
        )
        self.assertTrue(out.json()["within_tolerance"])

    def test_compare(self):
        a = {
            "question": "q",
            "system": "a",
            "claims": [True, False],
            "retrieved": ["x"],
            "expected": ["x", "y"],
            "seconds": 2,
            "cost": 0,
        }
        b = dict(a, system="b", claims=[True])
        self.assertEqual(compare([a, b])["a"]["recall"], 0.5)
        with self.assertRaises(ValueError):
            compare([a])

    def test_import(self):
        rows = intake.review_seeds(
            b'{"papers":[{"title":"Test","is_retracted":true,"sections":[["fake","text"]]}]}'
        )
        self.assertTrue(rows[0]["flagged"])
        self.assertNotIn("sections", rows[0])
        with self.assertRaises(ValueError):
            intake.review_seeds(b'{"papers":[]}')

    def test_panel_retries_invalid_reference(self):
        def bad_ids(prompt, data, review=False):
            if "findings" in data:
                return {"note": "This uses a fabricated citation.", "ids": ["C999"]}
            if "finding" in data:
                return {
                    "note": "Replication requires checking independent observations."
                }
            return model(prompt, data, review)

        with TemporaryDirectory() as d:
            s = run(
                "travel",
                1,
                archive=Archive(d + "/db"),
                search=search,
                ask=bad_ids,
                extended=True,
            )
            self.assertEqual(s["rounds"][0]["reviews"]["Novelty"]["ids"], ["C1"])

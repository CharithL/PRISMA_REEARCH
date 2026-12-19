import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from investigation import corpus, strict
from investigation.semantic import candidates
from investigation.structured import schema


class StrictStudy(unittest.TestCase):
    def test_dedup_and_retraction(self):
        def paper(n):
            return {
                "id": n,
                "source": "MED",
                "doi": "10.1/" + str(n),
                "title": "Study " + str(n),
                "abstractText": "Finding " + str(n),
            }

        rows = [
            paper(1),
            dict(paper(2), title="STUDY 1"),
            dict(paper(3), pubTypeList=["Retracted publication"]),
            paper(4),
        ]
        with (
            TemporaryDirectory() as tmp,
            patch(
                "investigation.corpus.get",
                return_value={"resultList": {"result": rows}},
            ),
        ):
            out = corpus.collect(Path(tmp), 2)
            self.assertEqual(out["counts"]["duplicates"], 1)
            self.assertEqual(out["counts"]["flagged"], 1)
            with self.assertRaises(ValueError):
                corpus.collect(Path(tmp), 3)

    def test_no_model_fallback(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"STUDY_GGUF": ""}):
            calls = strict.Calls(Path(tmp), ask=lambda *a, **kw: {})
            with self.assertRaises(ValueError):
                strict.plan(calls)
            self.assertEqual(calls.log, [])
            self.assertEqual(list(calls.folder.iterdir()), [])

    def test_strict_screening_manifest(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            papers = [{"doi": "10.1/example"}]
            base = root / "decisions"
            base.mkdir()
            row = {
                "label": "A",
                "doi": papers[0]["doi"],
                "model": "m",
                "tokenizer": "t",
                "tokens": 50,
                "logits": {"A": 1, "B": 0, "C": 0, "D": 0},
                "signature": corpus.digest(
                    ["m", "t", corpus.QUESTION, corpus.PROMPT, corpus.LABELS, papers]
                ),
            }
            file = base / "00000.json"
            with self.assertRaises(FileNotFoundError):
                strict.checked_rows(root, papers)
            file.write_text(json.dumps(row))
            self.assertEqual(strict.checked_rows(root, papers), [row])
            for bad in [
                {"label": "B"},
                {"tokens": 0},
                {"signature": "invalid"},
                {"doi": "other"},
            ]:
                file.write_text(json.dumps(dict(row, **bad)))
                with self.assertRaises(ValueError):
                    strict.checked_rows(root, papers)

    def test_evidence_exactness_and_rejection(self):
        doc = {"doi": "x", "sections": [["Abstract", "A direct result."]]}
        state = {"id": "1", "claims": {}, "edges": []}
        opts = [{"text": "A direct result.", "offset": 0}]

        def review(stage, *args):
            if stage.startswith("Extract"):
                return {"sentence": 1, "relationship": "causal_claim"}
            return {"relevant": True, "causal": False, "reason": "Association only"}

        strict.evidence(review, state, [(doc, opts)])
        self.assertIn(
            ["1/C1", "CAUSALITY_DISPUTED", "outcome:worker productivity"],
            state["edges"],
        )
        opts[0]["offset"] = 1
        with self.assertRaises(ValueError):
            strict.evidence(review, state, [(doc, opts)])
        with self.assertRaises(RuntimeError):
            strict.evidence(lambda *a: {"sentence": 0}, {"claims": {}}, [(doc, opts)])

    def test_span_locations(self):
        text = "One.   Two?\nThree!"
        self.assertEqual(
            [text[i : i + len(t)] for i, t in candidates(text)],
            ["One.", "Two?", "Three!"],
        )
        self.assertEqual(
            schema("Extract doi", {"sentences": {"1": "text"}})["properties"][
                "sentence"
            ]["enum"],
            [0, 1],
        )

    def test_strict_is_immutable(self):
        from investigation.director import Archive, run

        with TemporaryDirectory() as tmp:
            db = Archive(Path(tmp) / "db")
            db.save({"id": "x", "study": {"count": 5}, "edges": []})
            with self.assertRaises(ValueError):
                run("topic", archive=db, resume="x")

    def test_no_silent_shortfall(self):
        with TemporaryDirectory() as tmp, self.assertRaises(RuntimeError):
            strict.shortlist(Path(tmp), [{"pmcid": ""}], [0], [[]], lambda _: [1], 1, 1)

import _sandbox  # noqa: F401,I001  (first import: the test sandbox, tests/_sandbox.py)
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import own_recall


class OwnRecallTest(unittest.TestCase):
    def test_plan_produces_then_recalls_its_own_modules(self):
        turns = own_recall.plan(3, 20)
        self.assertEqual(len(turns), 20)
        produce = [m for k, m in turns if k == "produce"]
        recall = [m for k, m in turns if k == "recall"]
        self.assertEqual([k for k, _ in turns[:10]], ["produce"] * 10)
        self.assertEqual(sorted(produce), sorted(recall))
        self.assertEqual(own_recall.plan(3, 20), turns, "deterministic per conversation")
        self.assertNotEqual(own_recall.plan(4, 20), turns)

    def test_parse_code(self):
        self.assertEqual(own_recall.parse_code("CODE=QWERTY; PURPOSE=x"), "QWERTY")
        self.assertEqual(own_recall.parse_code("Sure. CODE = ABCDEF"), "ABCDEF")
        self.assertIsNone(own_recall.parse_code("I do not remember"))

    def test_filler_is_deterministic(self):
        self.assertEqual(own_recall.filler(1, 600), own_recall.filler(1, 600))
        self.assertNotEqual(own_recall.filler(1, 600), own_recall.filler(2, 600))

    def test_run_scores_recall_against_the_models_own_answers(self):
        answers = {}

        def fake_ask(base, key, model, msgs, max_tokens):
            q = msgs[-1]["content"]
            module = q.split("'")[1]
            if q.startswith("Module"):
                answers[module] = "".join(chr(65 + (ord(c) * 7 + i) % 26) for i, c in enumerate(module[:6].ljust(6, "x")))
                return f"CODE={answers[module]}; PURPOSE=it works.", {"prompt_tokens": 100 * len(msgs),
                                                                       "prompt_tokens_details": {"cached_tokens": 50}}, 0.1
            wrong = module == "ledger"
            code = "ZZZZZZ" if wrong else answers[module]
            return f"CODE={code}", {"prompt_tokens": 100 * len(msgs)}, 0.1

        with patch.object(own_recall, "ask", fake_ask):
            rows = own_recall.run_conv("http://x", None, "m", 0, 6, 100, 32)
        recall = [r for r in rows if r["kind"] == "recall"]
        self.assertEqual(len(recall), 3)
        for r in recall:
            self.assertEqual(r["correct"], r["module"] != "ledger")
        s = own_recall.summary(rows)
        self.assertEqual((s["produce"], s["produce_valid"], s["recall"]), (3, 3, 3))
        with tempfile.TemporaryDirectory() as t:
            a, b = Path(t, "a.jsonl"), Path(t, "b.jsonl")
            for path, flip in ((a, False), (b, True)):
                with open(path, "w") as f:
                    for r in rows:
                        r2 = dict(r)
                        if flip and r["turn"] == 4:
                            r2.update(sha256="other", correct=not r.get("correct"))
                        f.write(json.dumps(r2) + "\n")
                    f.write(json.dumps(own_recall.summary(rows)) + "\n")
            c = own_recall.compare(str(a), str(b))
        self.assertEqual(c["turns"], 6)
        self.assertEqual(c["text_equal"], 5)
        self.assertEqual(c["first_text_difference"], {0: 4})


if __name__ == "__main__":
    unittest.main()

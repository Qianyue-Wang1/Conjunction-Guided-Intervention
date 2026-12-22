import unittest
from pathlib import Path

from feedback import transform, PROMPTS
from rollout import rollout
from train import read_rows


class TrainingTests(unittest.TestCase):
    def test_feedback(self):
        for text in ["contains the final answer", "correct but imcomplete",
                     "right track: hint", "not contribute: hint"]:
            result = transform(text)
            self.assertEqual(result.count("<reasoning_feedback>"), 1)
            self.assertEqual(result.count("</reasoning_feedback>"), 1)
            if "hint" in text:
                self.assertIn("hint", result)
        self.assertIn("question1", PROMPTS["judge"].format(question="question1", reasoning="r"))

    def test_resume(self):
        def sample(prefix, remaining, active):
            if not prefix:
                return list("Wait"), False
            self.assertEqual("".join(prefix), "Waitfeedback")
            self.assertFalse(active)
            return ["!"], True

        result = rollout("q", sample, "".join, list, lambda q, r: "feedback", 20, 1)
        self.assertEqual("".join(result), "Waitfeedback!")

    def test_budget(self):
        def sample(prefix, remaining, active):
            return (list("Wait"), False) if active else (["!"], True)
        result = rollout("q", sample, "".join, list, lambda q, r: "too long", 5, 2)
        self.assertEqual("".join(result), "Wait!")

    def test_eos(self):
        result = rollout("q", lambda *args: ([1], True), None, None, None, 10, 2)
        self.assertEqual(result, [1])

    def test_examples(self):
        rows = read_rows(Path(__file__).parent / "data/example.jsonl")
        self.assertEqual(len(rows), 6)
        self.assertEqual(rows[0]["prompt"][-1]["role"], "user")


if __name__ == "__main__":
    unittest.main()

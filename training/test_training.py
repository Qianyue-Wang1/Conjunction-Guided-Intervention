import unittest
from pathlib import Path

from feedback import transform, PROMPTS
from functools import partial
from rollout import rollout as generate_rollout
from train import parse_config

rollout = partial(generate_rollout, settings={"sequence_limit": 4096, "truncate_to": 3840})
from train import read_rows


class TrainingTests(unittest.TestCase):
    def setUp(self):
        from unittest.mock import patch
        world = patch.dict("os.environ", {"WORLD_SIZE": "6"})
        world.start()
        self.addCleanup(world.stop)

    def test_config(self):
        _, config = parse_config([])
        self.assertEqual(config["grpo"]["num_generations"], 6)
        _, custom = parse_config(["--rank", "12", "--steps", "5"])
        self.assertEqual(custom["lora"]["r"], 12)
        self.assertEqual(custom["grpo"]["max_steps"], 5)

    def test_custom_config(self):
        import tempfile
        import json
        _, cfg = parse_config([])
        cfg["grpo"]["learning_rate"] = 0.00002
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "custom.json"
            path.write_text(json.dumps(cfg), encoding="utf8")
            _, loaded = parse_config(["--config", str(path)])
            self.assertEqual(loaded["grpo"]["learning_rate"], 0.00002)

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
        seen = []

        def sample(sequence):
            seen.append("".join(sequence))
            return (list("Wait"), False) if len(seen) == 1 else (["!"], True)

        result = rollout("q", ["P"], sample, "".join, list, lambda q, r: "feedback")
        self.assertEqual(seen, ["P", "PWaitfeedback"])
        self.assertEqual("".join(result), "Waitfeedback!")

    def test_complete_feedback(self):
        feedback = transform("contains the final answer")
        result = rollout("q", ["P"], lambda _: (list("Wait"), False),
                         "".join, list, lambda q, r: feedback)
        self.assertEqual("".join(result), "Wait" + feedback)

    def test_cutoff(self):
        result = rollout("q", ["P"], lambda _: (["x"] * 4096, False),
                         "".join, list, None)
        self.assertEqual(len(result), 3839)

    def test_early_stop(self):
        for tokens in [[151643], list("boxed")]:
            self.assertEqual(rollout("q", [], lambda _: (tokens, False),
                                     "".join, list, None), tokens)

    def test_rewards(self):
        from rewards import format_reward, length_reward, accuracy_reward
        from unittest.mock import patch
        from types import SimpleNamespace
        rows = [[{"content": value}] for value in
                ["42", "<reasoning_feedback>hint</reasoning_feedback>\n</think>\n43"]]
        with patch.dict("sys.modules", math_verify=SimpleNamespace(parse=lambda s, **kw: [s])):
            self.assertEqual(accuracy_reward(rows, ["42", "42"]), [1, 0])
            self.assertEqual(format_reward(rows), [0, 1])
            self.assertEqual(length_reward(rows, ["42", "42"]), [0.5, -0.5])
            self.assertEqual(length_reward(rows[:1], ["42"]), [0])

    def test_first_2000(self):
        from unittest.mock import Mock, patch
        from types import SimpleNamespace
        _, cfg = parse_config([])
        load = Mock(return_value=[{"problem": str(i), "solution": "ok"} for i in range(2000)])
        with patch.dict("sys.modules", datasets=SimpleNamespace(load_dataset=load)):
            rows = read_rows(cfg["data"], cfg["data_revision"])
        load.assert_called_once_with("SevenAIGmbH/MATH-lighteval", "default",
                                     split="train[:2000]", revision=cfg["data_revision"])
        self.assertEqual([row["prompt"][-1]["content"] for row in rows],
                         [str(i) for i in range(2000)])


if __name__ == "__main__":
    unittest.main()

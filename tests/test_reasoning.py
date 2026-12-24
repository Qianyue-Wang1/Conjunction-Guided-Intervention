import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from common.stream import format_chunk
from reasoning.run import think_with_me, feed_back_transformation


class ReasoningTest(unittest.TestCase):
    def test_resume(self):
        def stream(text, reason):
            out = SimpleNamespace(text=text, finish_reason="stop", stop_reason=reason)
            chunk = SimpleNamespace(request_id="test", outputs=[out], finished=True)
            data = json.dumps(format_chunk(chunk, ""))
            return io.BytesIO(f"data: {data}\n\n".encode())

        judge = {"choices": [{"message": {"content": "yes,correct and complete"}}]}
        with patch("reasoning.client.post", side_effect=[stream("first", "Wait"), stream("final", None)]) as post, patch(
            "reasoning.llm_as_a_judge.post", return_value=io.StringIO(json.dumps(judge))
        ):
            answer, trace, count, reasons, *_ = think_with_me("test")
        self.assertEqual((answer, count, reasons), ("firstfinal", 1, ["Wait", None]))
        self.assertEqual(trace[-1]["content"], "final")
        self.assertIn("</reasoning_feedback>", post.call_args.args[1]["chat_history"][-1]["content"])

    def test_feedback(self):
        for verdict in ("right track", "little error", "incorrect reasoning"):
            self.assertIn("hint", feed_back_transformation(verdict, "hint"))

    def test_direct(self):
        with patch("reasoning.client.generate", return_value=("done", False, None)):
            self.assertEqual(think_with_me("test")[2], 0)


    def test_cli_uses_original_stops(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from reasoning.run import main

        with TemporaryDirectory() as directory:
            source = Path(directory) / "input.jsonl"
            output = Path(directory) / "result.jsonl"
            source.write_text(json.dumps({"question": "test", "id": 1}), encoding="utf8")
            argv = ["reasoning.run", str(source), "--output", str(output)]
            with patch("sys.argv", argv), patch("reasoning.client.generate",
                    return_value=("done", False, None)) as generate:
                main()
            self.assertEqual(generate.call_args.args[1], ["\n\nWait", "Wait", "wait", "But wait", "alternative", "Alternative"])
            result = json.loads(output.read_text(encoding="utf8"))
            self.assertEqual((result["id"], result["inter_count"], result["pre_reasoning"]), (1, 0, "done"))

"""Streamlit-independent execution and scoring for paired reasoning runs."""
import os
import re
from dataclasses import dataclass, field
from queue import Queue, Empty
from threading import Event, Thread
from time import perf_counter

from configs.settings import TARGET_URL
from reasoning import client
from reasoning.run import STOPS, chat_history_construct, feed_back_transformation, get_eval_llm

BASELINE = os.getenv("BASELINE_URL") or TARGET_URL
OPTIONS = {
    "给出答案": "correct and complete",
    "继续推理": "correct but incomplete",
    "局部修正": "correct with little error",
    "换个思路": "incorrect reasoning",
}


def answer(text):
    """Read the final balanced LaTeX box, including nested fractions."""
    matches = list(re.finditer(r"\\boxed\s*\{", text))
    if not matches:
        return ""
    start = matches[-1].end()
    depth = 1
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        if text[i] == "}":
            depth -= 1
            if not depth:
                return text[start:i].strip()
    return ""


def score(text, reference):
    def normalize(value):
        return re.sub(r"\s+", "", value.strip().strip("$"))
    result = answer(text)
    return bool(result) and normalize(result) == normalize(answer(reference) or reference)


@dataclass
class Track:
    text: str = ""
    status: str = "连接中"
    feedback: list = field(default_factory=list)
    start: float = 0
    elapsed: float = 0
    done: bool = False
    error: str = ""
    waiting: bool = False
    replies: Queue = field(default_factory=Queue)


class Run:
    def __init__(self, question, reference, human, compare):
        self.question, self.reference, self.human = question, reference, human
        self.tracks = [Track() for _ in range(2 if compare else 1)]
        self.cancel = Event()

    def launch(self):
        for idx, track in enumerate(self.tracks):
            Thread(target=self.work, args=(track, idx == 0), daemon=True).start()

    def work(self, track, interactive):
        track.start = perf_counter()
        try:
            history = chat_history_construct(self.question)
            final = False
            while not self.cancel.is_set():
                track.status = "生成答案" if final else "推理中"
                finish = None
                offset = len(track.text)
                for _ in range(9 if track.feedback else 1):
                    finish = None
                    track.text = track.text[:offset]
                    for delta, paused, reason, finish in client.stream(
                        history, STOPS if interactive else None, TARGET_URL if interactive else BASELINE
                    ):
                        if self.cancel.is_set():
                            return
                        track.text += delta
                    if not finish:
                        raise RuntimeError("生成流提前断开，请检查目标模型服务。")
                    if not paused or len(track.text) - offset >= 5:
                        break
                if finish == "length":
                    raise RuntimeError("已达到上下文或生成长度上限。")
                if final or not interactive or not paused:
                    track.status = "已完成"
                    return
                if len(history) == 1:
                    history.append({"role": "assistant", "content": "", "partial": True})
                history[-1]["content"] += track.text[offset:]
                track.status = "等待人工反馈" if self.human else "Judge 评估中"
                if len(track.feedback) >= 10:
                    verdict, hint = "correct and complete", ""
                    label = "达到反馈上限，生成答案"
                elif self.human:
                    track.waiting = True
                    while not self.cancel.is_set():
                        try:
                            label, hint = track.replies.get(timeout=0.5)
                            break
                        except Empty:
                            if perf_counter() - track.start > 3600:
                                raise TimeoutError("人工反馈已超时。")
                    track.waiting = False
                    if self.cancel.is_set():
                        return
                    verdict = OPTIONS[label]
                    label += (" · " + hint) if hint else ""
                else:
                    verdict, hint = get_eval_llm(self.question, track.text)
                    if not verdict:
                        raise RuntimeError("Judge 未返回反馈。")
                    label = verdict
                track.feedback.append((len(track.text), str(reason), label))
                history[-1]["content"] += feed_back_transformation(verdict, hint)
                final = "correct and complete" in verdict.lower()
        except Exception as exc:
            track.error = f"{track.status} · {exc}"
            track.status = "运行失败"
        finally:
            if self.cancel.is_set():
                track.status = "已停止"
            track.waiting = False
            track.elapsed = perf_counter() - track.start
            track.done = True

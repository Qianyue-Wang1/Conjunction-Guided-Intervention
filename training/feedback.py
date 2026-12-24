"""Feedback templates adapted from the supplied Open-R1 experiment."""
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen

PROMPTS = json.loads(Path(__file__).with_name("prompts.json").read_text(encoding="utf8"))



def transform(answer):
    verdict = answer.lower().replace("imcomplete", "incomplete")
    expression_error = answer.partition(":")[2]
    if "correct but incomplete" in verdict or "does not contain" in verdict:
        return "\n<reasoning_feedback>\n1. The current reasoning is correct, but incomplete.\n2. The existing reasoning is correct, yet it fails to reach the final answer to the question, which is why it's incomplete.\n3. Proceed with further reasoning by building on the current logical flow, strictly adhering to the question at hand, and avoid introducing new, unrelated lines of thought.</reasoning_feedback>\nThe continue further reasoning to the question is:"
    if "right track" in verdict:
        return "\n<reasoning_feedback>\n1. The current reasoning is on the right track.\n2. The current reasoning is mostly correct, but there are minor issues with the way it's expressed.\n3. Moving forward, refine the existing reasoning by correcting the expression errors, taking into account the user's suggestions:" + expression_error + '</reasoning_feedback>\n The continue reasoning to the question is:'
    if "not contribute" in verdict or "incorrect reasoning" in verdict:
        return '\n<reasoning_feedback>\n1. The current reasoning is incorrect.\n2. The existing line of reasoning has no relevance to answering the question.\n3. Discard the current approach and start exploring a new solution, taking into account the suggestions provided by the user:' + expression_error + '</reasoning_feedback>\nThe new reasoning to the question is:'
    if "contains the final answer" in verdict or "correct and complete" in verdict:
        return "\n<reasoning_feedback>\n1. The current reasoning process is accurate and comprehensive, leaving no important details or logical gaps.\n2. Generate the token '</think>' right away to halt any subsequent reasoning steps promptly.\n3. Relying on the now-completed reasoning process that has been carried out, directly provide the final solution to the problem at hand. </reasoning_feedback>\nThe Final answer to the question is:"
    return '\n<reasoning_feedback>\nFurther your current reasoning and get the final answer of the question.</reasoning_feedback>\n The continue further reasoning to the question is:'


def judge(question, reasoning, settings):
    words = reasoning.split(" ")
    if len(words) > settings["judge_word_limit"]:
        reasoning = " ".join(words[-settings["judge_keep_words"]:])
    prompt = PROMPTS["judge"].format(question=question, reasoning=reasoning)
    body = {"model": os.getenv("JUDGE_MODEL", "judge"),
            "messages": [{"role": "user", "content": prompt}]}
    url = os.getenv("JUDGE_URL", "http://127.0.0.1:7022/v1/chat/completions")
    endpoints = os.getenv("JUDGE_URLS", "").split(",")
    if endpoints[0]:
        url = endpoints[int(os.getenv("LOCAL_RANK", "0")) % len(endpoints)].strip()
    req = Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=300) as response:
        answer = json.load(response)["choices"][0]["message"]["content"]
    return transform(answer)

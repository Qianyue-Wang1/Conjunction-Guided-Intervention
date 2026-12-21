import json
from configs.settings import ROOT, JUDGE_MODEL, JUDGE_URL
from .client import post

TEMPLATES = json.loads((ROOT / "prompts/judge.json").read_text(encoding="utf8"))


def llm_eval(question, reasoning):
    prompt = TEMPLATES["evaluation"].format(question=question, reasoning=reasoning)
    payload = {"model": JUDGE_MODEL, "messages": [{"role": "user", "content": prompt}]}
    with post(JUDGE_URL, payload) as response:
        return json.load(response)["choices"][0]["message"]["content"]

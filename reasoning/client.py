import json
from urllib.request import Request, urlopen
from configs.settings import TARGET_URL


def post(url, payload):
    request = Request(url, data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    return urlopen(request, timeout=600)


def stream(history, stops, url=TARGET_URL):
    payload = {"chat_history": history, "stop_tokens": stops}
    with post(url, payload) as response:
        for line in response:
            line = line.strip()
            if not line.startswith(b"data: ") or line == b"data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            choice = chunk["choices"][0]
            yield choice["delta"]["content"], chunk["require_feedback"], choice["stop_reason"], choice["finish_reason"]


def generate(history, stops):
    parts = []
    for text, paused, reason, _ in stream(history, stops):
        parts.append(text)
    if not parts:
        raise RuntimeError("Empty generation stream")
    return "".join(parts), paused, reason

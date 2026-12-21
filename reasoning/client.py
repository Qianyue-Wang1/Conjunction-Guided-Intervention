import json
from urllib.request import Request, urlopen
from configs.settings import TARGET_URL


def post(url, payload):
    request = Request(url, data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    return urlopen(request, timeout=600)


def generate(history, stops):
    payload = {"chat_history": history, "stop_tokens": stops}
    parts = []
    with post(TARGET_URL, payload) as response:
        for line in response:
            line = line.strip()
            if not line.startswith(b"data: ") or line == b"data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            choice = chunk["choices"][0]
            parts.append(choice["delta"]["content"])
    if not parts:
        raise RuntimeError("Empty generation stream")
    return "".join(parts), chunk["require_feedback"], choice["stop_reason"]

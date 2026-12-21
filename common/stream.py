from .clock import get_cst_time


def format_chunk(chunk, full_response):
    out = chunk.outputs[-1]
    return {
        "id": chunk.request_id,
        "object": "chat.completion.chunk",
        "created": get_cst_time(),
        "model": "target",
        "choices": [
            {
                "index": 0,
                "delta": {
                    "role": "assistant",
                    "content": out.text[len(full_response):],
                },
                "finish_reason": out.finish_reason,
                "stop_reason": out.stop_reason,
            }
        ],
        # any stop caused by stop sequences is not a real stop,
        "require_feedback": chunk.finished and out.finish_reason == "stop" and out.stop_reason is not None,
        "finished": chunk.finished,
    }

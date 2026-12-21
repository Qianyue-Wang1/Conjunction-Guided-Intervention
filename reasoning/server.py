import json
import uvicorn
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from common.engine import load_engine
from common.stream import format_chunk

app = FastAPI()
engine, adapter = load_engine()


@app.post("/generate")
async def generate(info: dict):
    async def events():
        previous = ""
        async for chunk in engine.generate(
            info["chat_history"], temperature=0.6, top_p=0.95,
            stop=info["stop_tokens"], lora_request=adapter,
        ):
            if chunk and chunk.outputs:
                yield f"data: {json.dumps(format_chunk(chunk, previous))}\n\n"
                previous = chunk.outputs[-1].text
    return StreamingResponse(events(), media_type="text/event-stream")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=7107)

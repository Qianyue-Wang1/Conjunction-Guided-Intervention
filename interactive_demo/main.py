from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.engine import load_engine
from common.stream import format_chunk
from configs.settings import ROOT, FEEDBACK
import json
from copy import deepcopy
from typing import List, Dict
import uvicorn
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import StreamingResponse

from session_db_manager import SessionDatabaseManager
from schemas import ChatRequest

app = FastAPI()
llm_model, lora_request = load_engine()
session_db = SessionDatabaseManager(str(ROOT / "interactive demo/database/sessions.db"))
KEEP_FEEDBACK = False

@app.post("/v1/chat/completions", response_class=StreamingResponse)
async def chat(request: ChatRequest, req: Request) -> StreamingResponse:
    """
    流式聊天接口。
    :param session_id: 会话 ID
    :param request: 请求体，包含消息、温度、top_p
    :return: SSE 格式的流式响应
    """
    with open(FEEDBACK, 'r', encoding='utf-8') as f:
        FEEDBACK_MIND_CONTENT = json.load(f)

    session_id = request.session_id
    session = session_db.get_session(session_id)
    if not session:
        session = session_db.create_session(session_id)

    chat_history: List[Dict[str, str]] = deepcopy(session["history"])
    if request.feedback_type is None:
        chat_history.append({"role": "user", "content": request.messages[-1]['content']})
    else:
        if request.feedback_type not in FEEDBACK_MIND_CONTENT or chat_history[-1]["role"] != "assistant":
            raise HTTPException(400, "Invalid feedback or session")
        latest_res = chat_history.pop()['content'].rstrip()
        mind_content = FEEDBACK_MIND_CONTENT[request.feedback_type]
        additional_content= request.feedback_message if request.feedback_message is not None else ""

        if "yes,correct and complete" in request.feedback_type:
            #mind_content= mind_content+"</reasoning_feedback>\n"  #TODO后面这个选项选择后，强行停止 require_feedback =False ，保证效果稳定
            mind_content= mind_content+"</reasoning_feedback>\nThe Final answer to the question is:"
        elif "yes,correct with little error" in request.feedback_type:
            mind_content= mind_content+additional_content+"</reasoning_feedback>\n The continue further reasoning to the question is:"
        elif "no,incorrect reasoning" in request.feedback_type:
            mind_content= mind_content+additional_content+"</reasoning_feedback>\n The new reasoning to the question is:"
        else:
            mind_content= mind_content+additional_content+"</reasoning_feedback>\n The continue reasoning to the question is:"


        latest_res = latest_res + mind_content

        chat_history.append({"role": "assistant", "content": latest_res})  # ignore `messages`


    generator = llm_model.generate(
        chat_history,
        temperature=request.temperature,
        top_p=request.top_p,
        #stop=['Wait', 'wait'],
        stop=['Wait', 'wait', 'Alternatively','alternative'],
        lora_request=lora_request,
    )

    if request.feedback_type and not KEEP_FEEDBACK: chat_history = session['history']

    async def event_generator():
        """
        SSE format response generator while update session database
        """
        full_response = ""
        interrupt_flag = False
        async for chunk in generator:

            # Check if the request is disconnected
            if await req.is_disconnected():
                interrupt_flag = True
                break

            if chunk is None or not chunk.outputs: continue
            formatted_chunk = format_chunk(chunk, full_response)
            full_response = chunk.outputs[-1].text
            yield f"data: {json.dumps(formatted_chunk)}\n\n"

        # update session history
        if not interrupt_flag:
            if chat_history[-1]['role'] == 'user':  # new question
                chat_history.append({"role": "assistant", "content": full_response})
            else:  # old question with feedback
                chat_history[-1]['content'] += full_response
            session_db.update_session(session_id, chat_history)
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive"
        }
    )

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=6668)

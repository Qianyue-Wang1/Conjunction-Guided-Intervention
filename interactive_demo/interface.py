# James decides to run 3 sprints 3 times a week.  He runs 60 meters each sprint.  How many total meters does he run a week?

import os
os.environ['GRADIO_ANALYTICS_ENABLED'] = 'False'

import re
import sys
import copy
import uuid
import types
from typing import List, Dict, Optional
import openai
import gradio as gr
from gradio.components.chatbot import Message, ChatMessage, MessageDict
from gradio.exceptions import Error

base_url = os.getenv("DEMO_URL", "http://127.0.0.1:6668")


def cleandoc(doc):
    """Clean up indentation from docstrings.

    Any whitespace that can be uniformly removed from the second line
    onwards is removed."""
    try:
        lines = doc.expandtabs().split('\n')
    except UnicodeError:
        return None
    else:
        # Find minimum indentation of any non-blank lines after first line.
        margin = sys.maxsize
        for line in lines[1:]:
            content = len(line.lstrip())
            if content:
                indent = len(line) - content
                margin = min(margin, indent)
        # Remove indentation.
        if lines:
            lines[0] = lines[0].lstrip()
        if margin < sys.maxsize:
            for i in range(1, len(lines)): lines[i] = lines[i][margin:]
        # Remove any trailing or leading blank lines.
        # ============================= Remove the code that deletes trailing blank lines =========================
        # while lines and not lines[-1]:
        #     lines.pop()
        # ============================= End =============================
        while lines and not lines[0]:
            lines.pop(0)
        return '\n'.join(lines)


def _custom_postprocess_message_messages(
    self, message: MessageDict | ChatMessage
) -> Message:
    message = copy.deepcopy(message)
    if isinstance(message, dict):
        message["content"] = self._postprocess_content(message["content"])
        msg = Message(**message)  # type: ignore
    elif isinstance(message, ChatMessage):
        message.content = self._postprocess_content(message.content)  # type: ignore
        msg = Message(
            role=message.role,
            content=message.content,  # type: ignore
            metadata=message.metadata,  # type: ignore
            options=message.options,
        )
    elif isinstance(message, Message):
        return message
    else:
        raise Error(
            f"Invalid message for Chatbot component: {message}", visible=False
        )

    # ============================= Use Custom cleandoc instead of `inspect` library =========================
    # msg.content = (
    #     inspect.cleandoc(msg.content)
    #     if isinstance(msg.content, str)
    #     else msg.content
    # )
    msg.content = (
        cleandoc(msg.content)
        if isinstance(msg.content, str)
        else msg.content
    )
    # ============================= End =============================
    return msg


def generate_session_id():
    return str(uuid.uuid4().hex)


def create_gradio_interface():
    with gr.Blocks(css="body, .gradio-container { background:#f4f6f8!important; } .gradio-container { max-width:1440px!important; margin:auto; } .hero { padding:28px 4px 18px; border-bottom:1px solid #dce4ea; margin-bottom:18px; } .eyebrow { color:#0f766e; font-size:12px; font-weight:700; letter-spacing:.12em; text-transform:uppercase; } .hero h1 { margin:5px 0 6px; font-size:30px; } .hero p { color:#667481; margin:0; font-size:14px; } .panel { background:white; border:1px solid #dce4ea; border-radius:8px; } .status { background:#e7f4f1; border:1px solid #c6e6df; border-radius:6px; padding:10px 12px; color:#155e59; font-size:13px; } footer { display:none!important; }""") as demo:
        gr.HTML('<div class="hero"><div class="eyebrow">Interactive reasoning laboratory</div><h1>Think-with-me</h1><p>让模型的思考可观察、可校正、可持续改进。</p></div>')
        gr.HTML('<div class="status">● 在线 · 流式推理已启用　｜　可解释 · 可干预 · 可迭代</div>')
        chatbot = gr.Chatbot(label="推理轨迹 · Reasoning trace", type="messages")
        # avoid remove `\n\n` in the end of message content, then the output of model will be correctly concatenated when feedback
        chatbot._postprocess_message_messages = types.MethodType(_custom_postprocess_message_messages, chatbot)

        with gr.Column(visible=True) as regular_part:
            msg = gr.Textbox(label="Message", placeholder="输入问题，开始一次可交互的推理…")
            submit = gr.Button("开始推理  →", variant="primary")

        with gr.Column(visible=False) as feedback_part:
            feedback_type = gr.Radio(
                label="当前推理是否符合预期？",
                choices=[
                   "1. Correct reasoning. The current reasoning contains the final answer to the question, so it is correct and complete. The reasoning process can be ended by generating </think>.\n",
    "2. Correct reasoning. The current reasoning is practical and rational, but it does not contain the final answer to the question. So it is correct but imcomplete. Further reasoning is needed to generate the final answer to the question.\n",
    "3. Incorrect reasoning. There are something wrong in the current reasoning, and need to modify the current reasoning. Suggestions for modified reasoning:\n",
    "4. Incorrect reasoning. The current reasoning is not related to the question, and a new reasoning is needed. Suggestions for exploring new reasoning:\n",
                    ], type="value"
            )
            feedback_message = gr.Textbox(label="补充意见（可选）", placeholder="指出错误位置，或给出新的探索方向…", lines=2)
            submit_feedback = gr.Button("提交反馈并继续  →", variant="primary")

        new_chat_button = gr.Button("＋ 新建会话", variant="secondary")

        # ------------------------------------------------------- Event function -------------------------------------------------------
        session_id = gr.State(value=generate_session_id)
        msg.submit(msg_process, inputs=[msg, chatbot], outputs=[msg, chatbot], queue=False).then(
            chat, inputs=[session_id, chatbot, feedback_type, feedback_message], outputs=[chatbot, regular_part, feedback_part, feedback_type, feedback_message]
        )
        submit.click(msg_process, inputs=[msg, chatbot], outputs=[msg, chatbot], queue=False).then(
            chat, inputs=[session_id, chatbot, feedback_type, feedback_message], outputs=[chatbot, regular_part, feedback_part, feedback_type, feedback_message]
        )
        feedback_message.submit(
            chat, inputs=[session_id, chatbot, feedback_type, feedback_message], outputs=[chatbot, regular_part, feedback_part, feedback_type, feedback_message]
        )
        submit_feedback.click(
            chat, inputs=[session_id, chatbot, feedback_type, feedback_message], outputs=[chatbot, regular_part, feedback_part, feedback_type, feedback_message]
        )
        new_chat_button.click(
            new_chat, inputs=None, outputs=[session_id, regular_part, feedback_part, chatbot, msg, feedback_type, feedback_message]
        )

    return demo

def process_chat(session_id, message, feedback_type=None, feedback_message=None):
    if feedback_type:
        feedback_type = {
            "1": "yes,correct and complete",
            "2": "yes,correct but imcomplete",
            "3": "yes,correct with little error",
            "4": "no,incorrect reasoning",
        }[feedback_type[0]]
    client = openai.Client(api_key="local", base_url=f'{base_url}/v1')
    stream = client.chat.completions.create(
        model="target",
        messages=[{"role": "user", "content": message}],
        extra_body={
            "session_id": session_id,
            "feedback_type": feedback_type,
            "feedback_message": feedback_message,
        },
        stream=True,
    )
    return stream


def msg_process(user_message: str, history: List[Dict[str, str]]):
    return "", history + [{"role": "user", "content": user_message}]

def chat(session_id: str, history: List[Dict[str, str]], feedback_type: Optional[str]=None, feedback_message: Optional[str]=None):
    feedback_type = None if not feedback_type else feedback_type
    feedback_message = None if not feedback_message else feedback_message

    if history[-1]["role"] == "assistant" and not feedback_type:
        raise Error("Select a feedback option.")
    message = history[-1]["content"]
    full_response = ""
    if feedback_type:
        stream = process_chat(session_id, "", feedback_type, feedback_message)
        full_response = history[-1]["content"]
    else:
        stream = process_chat(session_id, message, None, None)
        history.append({"role": "assistant", "content": ""})
        full_response = ""

    feedback_active = feedback_type is not None
    require_feedback = False
    for chunk in stream:
        require_feedback = chunk.require_feedback


        full_response += chunk.choices[0].delta.content or ""
        full_response = re.sub(r'(?:(?<=\s)|(?<=^))</think>(?=\s|$)', '`</think>`', full_response)
        full_response = re.sub(r'(?<=[\w\d\.\s])\*(?=[\w\d\.\s])', '\\*', full_response)  # 将 * 替换为 \*，避免markdown的语法解析 TODO 是否有额外场景？
        history[-1]["content"] = full_response

        yield history, gr.update(visible=not feedback_active), gr.update(visible=feedback_active), feedback_type, feedback_message
    # 生成是""的话就会报错，调整feedback的内容
    yield history, gr.update(visible=not require_feedback), gr.update(visible=require_feedback), None, None

def new_chat():
    return generate_session_id(), gr.update(visible=True), gr.update(visible=False), [], "", None, None


if __name__ == "__main__":
    create_gradio_interface().launch()

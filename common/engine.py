import json
import uuid
from functools import partial
from typing import AsyncGenerator, Optional, Union, List, Dict, Tuple
from transformers import AutoTokenizer
from vllm import SamplingParams, AsyncLLMEngine
from vllm.engine.arg_utils import AsyncEngineArgs
from fastapi.responses import StreamingResponse

class vllmModel():
    def __init__(self, model_path: str, debug: bool=False, **kwargs):
        """
        初始化大语言模型。
        :param model_path: 模型路径
        :param kwargs: 传递给 AsyncEngineArgs 的参数
        """
        args = AsyncEngineArgs(model=model_path, **kwargs)

        self.engine = AsyncLLMEngine.from_engine_args(args)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.debug = debug
        self.lora_requeset = kwargs.get("lora_request", None)

    def apply_template(self, chat_history: List[Dict[str, str]]) -> str:
        latest_role = chat_history[-1]["role"]

        tokenize_func = partial(
            self.tokenizer.apply_chat_template,
            tokenize=False,
            add_generation_prompt=True
        )
        if latest_role == "user":
            prompt = tokenize_func(conversation=chat_history)
        elif latest_role == "assistant":
            prompt = tokenize_func(conversation=chat_history[:-1])
            prompt += chat_history[-1]["content"]
        else:
            raise ValueError(f"Unsupported role: {latest_role}")

        if self.debug: from pprint import pprint; pprint(prompt)
        return prompt

    def generate(
        self,
        chat_messages: List[Dict[str, str]],
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: int = 8192,
        stop: Optional[List[str]] = ['\n\nWait', 'Wait', 'wait', 'But wait', 'alternative', 'Alternative'],
        lora_request: Optional[str] = None,
        request_id: Optional[str] = None,
    ):
        if request_id is None:
            request_id = str(uuid.uuid4())
        sampling_params = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            stop=stop,
        )
        prompt = self.apply_template(chat_messages)

        results_generator = self.engine.generate(
            prompt, sampling_params, request_id, lora_request=lora_request
        )
        return results_generator

def load_engine():
    from configs.settings import MODEL, LORA
    from vllm.lora.request import LoRARequest

    adapter = LoRARequest("feedback", 1, LORA) if LORA else None
    engine = vllmModel(
        model_path=MODEL, tensor_parallel_size=1, disable_log_stats=True,
        swap_space=8, gpu_memory_utilization=0.9, enable_prefix_caching=True,
        max_model_len=8192, enable_lora=bool(adapter),
    )
    return engine, adapter

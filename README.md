# Think-with-me

A reasoning model pauses at selected stop phrases and accepts feedback from a judge model or a person before continuing.

## Setup

Run commands from the project root in a GPU environment compatible with vLLM. The dependency versions have not been validated together.

    python -m pip install -r requirements.txt

## Training and model preparation

The original training scripts and dataset are missing. This checkout provides token preparation and a 7B LoRA adapter only. To prepare the default DeepSeek-R1-Distill-Qwen-7B model, set HUGGINGFACE_TOKEN in your environment and run

    python training/insert_new_token/llm_loader.py --path examples/tokens.txt

BASE_MODEL overrides the source. MODEL_PATH defaults to training/updated_model and must contain both model and tokenizer. Check token IDs against the adapter tokenizer before using a different base. To enable the adapter in either server, set the following environment variable in its shell

    export LORA_PATH="$PWD/training/trained_lora/2k_120steps_7b"

Unset LORA_PATH for base-only or merged weights. The engine context limit is 8192 tokens. Select GPUs with CUDA_VISIBLE_DEVICES.

## Reasoning

Start the target server in one terminal

    python -m reasoning.server

Start a judge in another terminal with suitable GPU resources

    vllm serve /path/to/judge --served-model-name judge --port 7022

Run the client in a third terminal

    python -m reasoning.run examples/questions.jsonl --output output/results.jsonl

Use --model human to enter feedback without a judge. Each nonblank JSONL row needs a question. The runner processes every row once and appends results. Prepare slices and repeats explicitly for benchmark comparisons. The previous experiment script selected rows 10 through 99 and repeated AIME examples. See configs/settings.py for TARGET_URL, JUDGE_URL and JUDGE_MODEL. Feedback and judge templates live in prompts/.

## Interactive demo

Run these commands in separate terminals. The backend loads its own model and does not need the batch server.

    python "interactive demo/main.py"
    python "interactive demo/interface.py"

Open the local Gradio URL. The UI uses DEMO_URL (default http://127.0.0.1:6668). Sessions are stored locally in interactive demo/database/. Do not publish session files.

## Tests

    python -m unittest discover -s tests

The tests simulate generation and feedback without loading a GPU model. The shared engine and streaming format live in common/.

This repository is still in code refactoring. If you need the completed source code, please contact Qianyue Wang by 202420145083@mail.scut.edu.cn.
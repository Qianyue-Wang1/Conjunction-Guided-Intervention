# Conjunction-guided Interactive Reasoning

A reasoning model pauses at selected stop phrases and accepts feedback from a judge model or a person before continuing.

## Setup

Run commands from the project root in a GPU environment compatible with vLLM. The dependency versions have not been validated together.

    python -m pip install -r requirements.txt

## Training and model preparation

Follow the [training guide](training/README.md) to prepare the extended backbone. Train your own LoRA adapter. The repository provides code only and does not include trained weights. Run [training/merge_lora.py](training/merge_lora.py) in the training environment to [export a standalone model](training/README.md#6-merge-lora-weights).

    python training/merge_lora.py --adapter training/trained_lora_adapter/paper

After merging, the exported model includes the adapter weights. In the inference or demo server shell, set

    export MODEL_PATH="$PWD/training/merged_model"
    unset LORA_PATH

## Reasoning

Follow the [reasoning guide](reasoning/README.md) ([中文](reasoning/README.zh-CN.md)) to load the trained backbone, configure pause strings, deploy the judge and run JSONL inference with model or human feedback.

## Interactive demo

Run these commands in separate terminals. The backend loads its own model and does not need the batch server.

    python "interactive demo/main.py"
    python "interactive demo/interface.py"

Open the local Gradio URL. The UI uses DEMO_URL (default http://127.0.0.1:6668). Sessions are stored locally in interactive demo/database/. Do not publish session files.

## Tests

    python -m unittest discover -s tests

The tests simulate generation and feedback without loading a GPU model. The shared engine and streaming format live in common/.

This repository is still in code refactoring. If you need the completed source code, please contact Qianyue Wang by 202420145083@mail.scut.edu.cn.
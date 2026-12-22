# Interactive GRPO training

Train a LoRA adapter for DeepSeek-R1-Distill-Qwen-7B with feedback inserted during generation. Run commands from the **repository root** in Bash.

**Checkpoint status.** The historical directory `training/trained_lora_adapter/2k_120steps_7b/` contains tokenizer and LoRA metadata. Its local 40-byte safetensors file contains zero tensors and is excluded from publication. Use a newly trained adapter or recover the original weights.

## 1. Set up the training environment

Use Linux, Python 3.10, Git and a CUDA GPU supporting BF16. The recipe uses one process on one GPU. Run the external judge separately on another GPU or host. The dependency pins come from experiment files and have not been tested together on GPU here.

    python3.10 -m venv .venv-train
    source .venv-train/bin/activate
    python -m pip install -r training/requirements.txt
    python -m pip check

The local [trainer](trainer.py) subclasses the [pinned TRL GRPOTrainer](https://github.com/huggingface/trl/blob/c04e84c4545acfaecdf7e0631ad07a86ab0fb2f6/trl/trainer/grpo_trainer.py). Leave site-packages unchanged. Keep this revision because the extension uses a private generation hook.

## 2. Add feedback tokens

    python training/prepare_tokens.py

For a local unmodified base add `--base /path/to/DeepSeek-R1-Distill-Qwen-7B`. The script loads the model on CPU, resizes the vocabulary, initializes both new input embeddings from the mean of preceding rows and saves model and tokenizer together to `training/updated_model/`. Reserve RAM and disk for a full model. Existing directories are protected from overwrite.

| Delimiter | Reference ID |
| --- | ---: |
| `<reasoning_feedback>` | 151665 |
| `</reasoning_feedback>` | 151666 |

These control markers each occupy one token. The reference tokenizer uses `special=false` so they remain visible during reward decoding with `skip_special_tokens=True`. Keep the same extended base for training and inference. The LoRA modules do not store the new embeddings.

## 3. Prepare JSONL examples

Each line needs nonempty strings `problem` and `solution`. The latter contains the math solution used by the reward function. Other columns are ignored. The script builds a conversation from the system message in [prompts.json](prompts.json) and the problem.

    python training/train.py --data training/data/example.jsonl --validate-data
    python training/test_training.py

The six included examples are for smoke testing. The local file `training/data/reference.jsonl` contains 98 examples copied from the supplied `train.json`. It is excluded from Git pending redistribution review. The original 2K dataset referenced by the recipe is missing. Supply your own JSONL for full training.

## 4. Start the feedback model

In a separate inference environment with vLLM, replace the placeholder with a compatible instruction model. Select an available GPU.

    CUDA_VISIBLE_DEVICES=1 vllm serve /path/to/judge --served-model-name judge --host 127.0.0.1 --port 7022

In the training shell, configure the OpenAI-compatible endpoint and served model name. These are the defaults.

    export JUDGE_URL=http://127.0.0.1:7022/v1/chat/completions
    export JUDGE_MODEL=judge

The endpoint must accept requests without authentication. A remote endpoint receives training questions and partial generations. Connection failures stop training when feedback is requested.

## 5. Run interactive GRPO

Start with a one-step smoke test. A short generation can finish without reaching a feedback marker.

    CUDA_VISIBLE_DEVICES=0 python training/train.py \
      --data training/data/example.jsonl --steps 1 --generations 2 \
      --accumulation 1 --completion-length 256 \
      --output training/trained_lora_adapter/smoke

Then run the recipe with your dataset and a fresh output directory.

    CUDA_VISIBLE_DEVICES=0 python training/train.py \
      --data /path/to/train.jsonl --model training/updated_model \
      --steps 120 --generations 6 --accumulation 10 \
      --completion-length 2048 --max-feedback 6 \
      --output training/trained_lora_adapter/run

Each prompt has one group of sampled completions. The local batch size equals the group size. Reduce `--generations` to 2 or shorten completions if memory is limited. This changes the experiment. Accumulation controls the number of groups per optimizer update.

1. Generate until EOS, the token budget, or a stop string (`wait`, `Wait`, `alternative`, `Alternative`).
2. At a marker, send the question and trajectory to the judge. [feedback.py](feedback.py) maps complete, incomplete, minor-error and incorrect verdicts to feedback templates.
3. Append the encoded feedback and resume from the extended context. The shared completion budget includes feedback. If the next block does not fit, finish without further feedback.
4. Pass the complete trajectory to TRL for group-relative scoring and LoRA updates. Inserted feedback participates in the completion mask and length calculation. There is no separate feedback loss mask.

## 6. Verify and load the adapter

    python training/check_adapter.py training/trained_lora_adapter/run
    export MODEL_PATH="$PWD/training/updated_model"
    export LORA_PATH="$PWD/training/trained_lora_adapter/run"

The training script runs the same header check after saving. It checks for LoRA A/B entries and valid byte ranges. It does not establish model quality. Keep `adapter_config.json`, `adapter_model.safetensors` and tokenizer files together. Set both variables in the server shell before following the [reasoning or demo instructions](../README.md). New run directories are ignored by Git.

## Reproduction notes

This is a reconstruction of the supplied Open-R1 experiment. The original entry point called GRPOTrainer directly. The modified installed TRL source was absent and the local custom trainer was incomplete. The local subclass temporarily replaces generation on the unwrapped model during scoring and restores it afterward. It uses Transformers generation and SDPA, with vLLM reserved for the judge. The historical multi-GPU run and exact checkpoint cannot be reproduced from these files alone.

| Setting | Source and choice |
| --- | --- |
| LoRA | Saved adapter config, rank 16, alpha 8, dropout 0.1, q_proj and v_proj. The reference YAML lists r=4. |
| Training duration | 120 optimizer steps inferred from the snapshot name. The reference recipe specifies three epochs. |
| Optimization | Learning rate 1e-5, cosine floor 0.1, warmup 0.03, BF16, gradient checkpointing, seed 42. |
| Sampling | Temperature 1, 4096 prompt tokens and 2048 completion tokens. The reconstructed loop allows six feedback insertions. |
| Reward | Reference weights for accuracy, format and length are 0, 0 and 1. Only the effective length term is computed. |

The length reward uses decoded character counts in the local group. It ranges from +0.5 for the shortest to -0.5 for the longest. Equal lengths score zero. Positive rewards require a parsed reference value to occur as a substring in the trajectory. This heuristic can match intermediate calculations or judge text. It is not a final-answer verifier.

The reward logic was adapted from the supplied Open-R1 code. See [its Apache 2.0 license](LICENSE.open-r1).

# Interactive GRPO training

Train a LoRA adapter for DeepSeek-R1-Distill-Qwen-7B with GRPO. Qwen2.5-72B-Instruct provides feedback while the target model generates each reasoning trajectory. Run all commands in Bash from the repository root.

## 1. Set up the training environment

Use Linux, Python 3.10, Git and NVIDIA GPUs with BF16 support. The six GPUs in section 5 train the target model.

    python3.10 -m venv .venv-train
    source .venv-train/bin/activate
    python -m pip install -r training/requirements.txt
    python -m pip check

The distributed recipe uses FlashAttention 2. Install a `flash-attn` build compatible with your PyTorch and CUDA versions. 

[InteractiveGRPOTrainer](trainer.py) extends the generation and scoring step in TRL. Install the revision pinned in [requirements.txt](requirements.txt). No edits to the installed package are required.

## 2. Add feedback tokens

Extend the base vocabulary before training.

    python training/prepare_tokens.py --output training/updated_model

If you change `--output`, use the same directory for `model` during training and `MODEL_PATH` during inference.

For a local unmodified base add `--base /path/to/DeepSeek-R1-Distill-Qwen-7B`. The script loads the model on CPU, resizes the vocabulary, initializes both new input embeddings from the mean of preceding rows and saves model and tokenizer together to `training/updated_model/`. Reserve RAM and disk for a full model. Existing directories are protected from overwrite.

| Marker | Purpose | Reference token ID |
| --- | --- | ---: |
| `<reasoning_feedback>` | Start of feedback | 151665 |
| `</reasoning_feedback>` | End of feedback | 151666 |

These control markers each occupy one token. The reference tokenizer uses `special=false` so they remain visible during reward decoding with `skip_special_tokens=True`. Keep the same extended base for training and inference. The LoRA modules do not store the new embeddings.

## 3. Training data

The training script loads the **first 2,000 examples** from the `train` split of [MATH-lighteval](https://huggingface.co/datasets/SevenAIGmbH/MATH-lighteval) in dataset order (`train[:2000]`). No manual download or sampling is required.

## 4. Start the feedback model

**Each reply applies only to the rollout that requested it.** A worker sends the question and its partial trajectory to the judge, then inserts the reply into that trajectory. Workers can issue requests concurrently. A rollout can finish without a request or receive feedback several times.

The judge stays frozen. Once the rollouts finish, the trainer computes the three rewards in section 5, compares trajectories for the same question and updates the target model’s LoRA parameters.

```mermaid
flowchart LR
    Q["One training question"]
    Q --> R1["Rollout 1"]
    Q --> R2["Rollout 2"]
    Q --> R3["Rollout 3"]
    Q --> R4["Rollout 4"]
    R1 <-->|Process feedback| J0["Judge 0"]
    R2 <-->|Process feedback| J1["Judge 1"]
    R3 <-->|Process feedback| J2["Judge 2"]
    R4 <-->|Process feedback| J3["Judge 3"]
    G["GRPO group reward calculation"]
    R1 --> G
    R2 --> G
    R3 --> G
    R4 --> G
    G --> L["Update target model LoRA"]
```

The diagram illustrates four rollouts. The paper recipe samples six per question.

### Start one shared service

Run the following command in a separate vLLM environment.

    vllm serve Qwen/Qwen2.5-72B-Instruct --served-model-name judge \
      --tensor-parallel-size 1 --max-model-len 32768 --port 7022 --host 127.0.0.1

The judge uses a 32,768-token context window shared by the input prompt and generated feedback.

For training on the same host, select the shared endpoint.

    unset JUDGE_URLS
    export JUDGE_MODEL=judge
    export JUDGE_URL=http://127.0.0.1:7022/v1/chat/completions

### Optional deployment with four independent judge services

Run the serving command once on each of four judge hosts. Replace `--host 127.0.0.1` with each host’s reachable private address. Replace the example hostnames below. Keep access on a trusted network because the client sends questions and trajectories without authentication. `JUDGE_URLS` takes precedence over `JUDGE_URL`.

    export JUDGE_MODEL=judge
    export JUDGE_URLS="http://judge-0:7022/v1/chat/completions,http://judge-1:7022/v1/chat/completions,http://judge-2:7022/v1/chat/completions,http://judge-3:7022/v1/chat/completions"

Each worker selects a judge by taking `LOCAL_RANK` modulo the endpoint count. Rollouts on the same worker share an endpoint and keep separate contexts. With six workers and four endpoints, requests are routed as follows.

| Worker `LOCAL_RANK` | Judge endpoint |
| --- | --- |
| 0, 4 | judge-0 |
| 1, 5 | judge-1 |
| 2 | judge-2 |
| 3 | judge-3 |

## 5. Configure and train

### Run the paper training recipe

| Setting | Distributed setting |
| --- | --- |
| LoRA | r=4, alpha 8, dropout 0.1, q_proj and v_proj |
| Sampling | 6 generations, batch size 1 per device, accumulation 10 |
| Optimization | 3 epochs, learning rate 1e-5, cosine floor 0.1, warmup ratio 0.03, seed 42 |
| Memory | BF16, FlashAttention 2, non-reentrant gradient checkpointing |
| Saving | Every 100 updates, keep one checkpoint, no evaluation or Hub upload |

The following commands use [paper.json](paper.json). Six workers generate one trajectory each for a group of six. If you change the worker count or batch size, the global batch size must remain divisible by `num_generations`.

Validate the configuration and dataset before launching training.

    WORLD_SIZE=6 python training/train.py --config training/paper.json --validate-data
    torchrun --standalone --nproc-per-node=6 training/train.py --config training/paper.json

### How a rollout receives feedback

1. Build a conversation from the system instruction and the example's `problem`. Render the chat template in [prompts.json](prompts.json), which starts the assistant response with `<think>`. Keep the last 4096 prompt tokens. Sample six trajectories for each question with Transformers, temperature 1.0 and `use_vllm=False`.
2. Generate **up to 2048 new tokens per call**. Stop strings are `\n\nWait`, `Wait`, `wait`, `But wait`, `alternative` and `Alternative`. The trainer checks the result after every call, including a call that exhausts its token budget.
3. Stop immediately on EOS, final token ID 151643 or the substring `boxed` anywhere in the decoded completion. This substring does not verify correctness. Otherwise, if the full sequence exceeds 4096 tokens, retain its first 3840 tokens and stop.
4. Send the original question and cumulative completion to the judge. For more than 8000 space-separated pieces, the judge receives the last 7800. The reference solution is reserved for reward calculation. The four verdicts request finalization, continued reasoning, a minor correction or a new approach. Unrecognized replies use a continuation prompt.
5. Decode the entire current sequence with special tokens skipped, append the feedback block and continuation cue, then tokenize again without adding special tokens. Rebuild the attention mask. When the feedback contains `accurate and comprehensive`, end the rollout immediately after insertion. Otherwise continue generation. The loop has no fixed interaction count.
6. Score each completion for accuracy, format and length. Gather the reward components across processes, compute their weighted sum, center within each six-sample group and scale by group standard deviation when enabled. GRPO updates LoRA parameters on `q_proj` and `v_proj`. The EOS mask includes the first EOS. There is no separate loss mask for judge feedback.

## 6. Merge LoRA weights

After training, run [merge_lora.py](merge_lora.py) in the training environment. It merges the adapter into the extended base used for training and exports the standalone model and tokenizer to a new directory.

    python training/merge_lora.py \
      --base training/updated_model \
      --adapter training/trained_lora_adapter/paper \
      --output training/merged_model

These paths are the defaults. The script merges in BF16 on CPU by default. Use `--device cuda` to merge on GPU. Reserve memory and disk space for the full model. The script preserves both inputs and refuses to overwrite an existing output directory.

After export, `training/merged_model/` includes the LoRA weights. Follow [inference step 3](../reasoning/README.md#3-start-the-backbone-terminal-1) to load this directory with `LORA_PATH` unset.

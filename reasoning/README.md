# Interactive reasoning

[中文](README.zh-CN.md)

Run the Bash commands from the repository root. For automatic feedback, open three terminals for the backbone, judge and client. Activate the appropriate Python environment in each.

## 1. Prepare the backbone

Trained weights are not included. Use **DeepSeek-R1-Distill-Qwen-7B** with its extended tokenizer and the LoRA adapter trained with interactive GRPO.

- If you already have a merged model, configure its path in step 3.
- If you start with the original base, follow [training step 2](../training/README.md#2-add-feedback-tokens) to run [prepare_tokens.py](../training/prepare_tokens.py). It registers `<reasoning_feedback>` and `</reasoning_feedback>` as individual tokens with IDs 151665 and 151666. Train your own LoRA adapter following [training step 5](../training/README.md#5-configure-and-train).

Install the dependencies in a vLLM-compatible inference environment.

    python -m pip install -r requirements.txt

## 2. Configure pauses

The `STOPS` list in [run.py](run.py) contains six case-sensitive strings by default.

    ["\n\nWait", "Wait", "wait", "But wait", "alternative", "Alternative"]

These strings are passed to vLLM as `stop` sequences and require no vocabulary changes. The two feedback tokens delimit the inserted feedback. To change the pause strings, edit `STOPS` in [run.py](run.py).

## 3. Start the backbone (terminal 1)

The commands below use `training/trained_lora_adapter/paper`, the default training output in [paper.json](../training/paper.json). If you changed the output directory, point `--adapter` or `LORA_PATH` to your own adapter directory.

### Option A. Load the merged model

If you already have a merged model, skip the merge command. Otherwise, run [merge_lora.py](../training/merge_lora.py) in the training environment as described in [training step 6](../training/README.md#6-merge-lora-weights), specifying the adapter path.

    python training/merge_lora.py --adapter training/trained_lora_adapter/paper

Start the server in the inference environment. The merged model includes the LoRA weights, so unset `LORA_PATH` to avoid applying the adapter twice.

    export MODEL_PATH="$PWD/training/merged_model"
    unset LORA_PATH
    CUDA_VISIBLE_DEVICES=0 python -m reasoning.server

### Option B. Load the adapter at runtime

If you keep the extended base and adapter separate, start the same service with these commands instead.

    export MODEL_PATH="$PWD/training/updated_model"
    export LORA_PATH="$PWD/training/trained_lora_adapter/paper"
    python training/check_adapter.py "$LORA_PATH"
    CUDA_VISIBLE_DEVICES=0 python -m reasoning.server

The [backbone server](server.py) accepts requests at `http://127.0.0.1:7107/generate`. It uses temperature 0.6 and `top_p` 0.95. The 8,192-token context window includes the prompt, generated text and feedback. Leave this process running.

## 4. Deploy the judge (terminal 2)

Use **Qwen2.5-72B-Instruct** to evaluate partial solutions. You can reuse an existing compatible service. This same-host example reserves GPU 0 for the backbone and shards one judge across GPUs 1–4. Adjust the device IDs and tensor parallel size to fit your hardware.

    CUDA_VISIBLE_DEVICES=1,2,3,4 vllm serve Qwen/Qwen2.5-72B-Instruct \
      --served-model-name judge --tensor-parallel-size 4 --max-model-len 32768 \
      --host 127.0.0.1 --port 7022

The judge uses the [evaluation prompt](../prompts/judge.json) to recommend finalizing the answer, continuing, correcting a minor error or trying a new approach. The client formats the response with the [feedback templates](../prompts/feedback3.json). After a complete verdict, the backbone generates one final segment.

## 5. Run inference (terminal 3)

Wait for both services to finish loading. The [example input](../examples/questions.jsonl) uses one JSON object per line. Each record requires a `question` string. Other fields are preserved in the output.

    {"question":"What is 17 times 23?"}

For automatic feedback, `JUDGE_MODEL` must match `--served-model-name`. These URLs and the model name are the [client defaults](../configs/settings.py).

    export TARGET_URL=http://127.0.0.1:7107/generate
    export JUDGE_URL=http://127.0.0.1:7022/v1/chat/completions
    export JUDGE_MODEL=judge
    python -m reasoning.run examples/questions.jsonl \
      --model llm --output output/results.jsonl

For human feedback, skip step 4 and run the following command. Enter a feedback choice from 1 to 4 at each pause.

    python -m reasoning.run examples/questions.jsonl \
      --model human --output output/human.jsonl

## 6. Inspect results

The client processes questions in order and appends one record per question. Use a fresh output filename for each run.

    tail -n 1 output/results.jsonl | python -m json.tool

| Field | Contents |
| --- | --- |
| `pre_reasoning` | Concatenated backbone output, including the final answer when generated |
| `total_interaction` | Original question, generated segments and verdicts |
| `inter_count` | Number of feedback insertions |
| `stop_reason` | Stop reason for each segment |
| `times_model`, `times_inter` | Generation and feedback times in seconds |

If no pause occurs, `inter_count` is zero and the client never calls the judge. The client requests feedback at most ten times. On the next pause, it inserts a finalization instruction automatically.

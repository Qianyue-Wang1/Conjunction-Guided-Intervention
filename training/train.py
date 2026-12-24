"""Distributed LoRA training with interactive GRPO rollouts."""
import argparse
import json
import os
from pathlib import Path

from check_adapter import check
from feedback import PROMPTS
from prepare_tokens import validate


def read_rows(source, revision=None):
    rows = []
    path = Path(source)
    if path.is_file():
        with path.open(encoding="utf-8-sig") as stream:
            records = (json.load(stream) if path.suffix.lower() == ".json"
                       else [json.loads(line) for line in stream if line.strip()])
        if not isinstance(records, list):
            raise ValueError(f"{source}: expected a JSON array")
        records = records[:2000]
    else:
        from datasets import load_dataset
        records = load_dataset(str(source), "default", split="train[:2000]", revision=revision)
        if len(records) != 2000:
            raise ValueError(f"{source}: expected 2,000 training examples")
    for i, row in enumerate(records, 1):
        if not isinstance(row, dict):
            raise ValueError(f"{source}:{i}: expected an object")
        if not all(isinstance(row.get(k), str) and row[k].strip() for k in ("problem", "solution")):
            raise ValueError(f"{source}:{i}: expected nonempty problem and solution strings")
        rows.append({"prompt": [{"role": "system", "content": PROMPTS["system"]},
                                {"role": "user", "content": row["problem"]}],
                     "solution": row["solution"]})
    if not rows:
        raise ValueError("No training examples")
    return rows


def parse_config(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("paper.json"))
    parser.add_argument("--validate-data", action="store_true")
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--attention", choices=["flash_attention_2", "sdpa"])
    parser.add_argument("--model")
    parser.add_argument("--data")
    parser.add_argument("--rank", type=int)
    overrides = {
        "output": ("output_dir", str), "steps": ("max_steps", int),
        "epochs": ("num_train_epochs", float), "generations": ("num_generations", int),
        "batch_size": ("per_device_train_batch_size", int),
        "accumulation": ("gradient_accumulation_steps", int),
        "completion_length": ("max_completion_length", int),
    }
    for name, (_, kind) in overrides.items():
        parser.add_argument("--" + name.replace("_", "-"), type=kind)
    args = parser.parse_args(argv)
    try:
        cfg = json.loads(args.config.read_text(encoding="utf-8-sig"))
        if args.data is not None and args.data != cfg["data"]:
            cfg.pop("data_revision", None)
        for name in ("attention", "model", "data"):
            if getattr(args, name) is not None:
                cfg[name] = getattr(args, name)
        if args.rank is not None:
            cfg["lora"]["r"] = args.rank
        g = cfg["grpo"]
        for name, (key, _) in overrides.items():
            if getattr(args, name) is not None:
                g[key] = getattr(args, name)
        if cfg["attention"] not in ("sdpa", "flash_attention_2"):
            parser.error("Invalid attention implementation")
        if min(cfg["lora"]["r"], g["num_train_epochs"], g["max_prompt_length"],
               g["max_completion_length"], g["gradient_accumulation_steps"],
               g["per_device_train_batch_size"]) < 1 or g["max_steps"] < -1 or g["max_steps"] == 0:
            parser.error("Use positive limits or max_steps=-1")
        if len(g["reward_weights"]) != 3:
            parser.error("Expected weights for accuracy, format and length")
        world = int(os.getenv("WORLD_SIZE", "1"))
        if g["num_generations"] < 2 or world * g["per_device_train_batch_size"] % g["num_generations"]:
            parser.error("Use at least two generations dividing the global batch")
        i = cfg["interaction"]
        if not (0 < i["truncate_to"] <= i["sequence_limit"] and
                0 < i["judge_keep_words"] <= i["judge_word_limit"] and i["stop_strings"]):
            parser.error("Invalid interaction limits or stop strings")
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(f"{args.config}: {error}")
    return args, cfg


def main():
    args, cfg = parse_config()
    g = cfg["grpo"]
    rows = read_rows(cfg["data"], cfg.get("data_revision"))
    print(f"Loaded {len(rows)} examples using {args.config}")
    if args.validate_data:
        return
    output = Path(g["output_dir"])
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from trl import GRPOConfig, GRPOTrainer
    from trainer import InteractiveGRPOTrainer
    from rewards import accuracy_reward, format_reward, length_reward

    if not hasattr(GRPOTrainer, "_generate_and_score_completions"):
        raise RuntimeError("Incompatible TRL generation API")
    set_seed(g["seed"])
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"], padding_side="left")
    validate(tokenizer)
    tokenizer.chat_template = PROMPTS["chat_template"]
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(cfg["model"], torch_dtype=torch.bfloat16,
                                                attn_implementation=cfg["attention"])
    if model.get_input_embeddings().num_embeddings != len(tokenizer):
        raise ValueError("Base model and tokenizer vocabulary sizes differ")
    adapter = LoraConfig(task_type="CAUSAL_LM", **cfg["lora"])
    config = GRPOConfig(
        **g, bf16=True, use_vllm=False, remove_unused_columns=False,
        report_to="wandb" if args.wandb else "none",
        log_completions=args.wandb, push_to_hub=False,
    )
    trainer = InteractiveGRPOTrainer(
        model=model, processing_class=tokenizer, args=config, peft_config=adapter,
        reward_funcs=[accuracy_reward, format_reward, length_reward], train_dataset=Dataset.from_list(rows),
    )
    trainer.interaction = cfg["interaction"]
    trainer.train()
    trainer.save_model(str(output))
    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(output)
        check(output)


if __name__ == "__main__":
    main()

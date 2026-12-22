"""One-process LoRA training with interactive GRPO rollouts."""
import argparse
import json
import os
from pathlib import Path

from check_adapter import check
from feedback import PROMPTS
from prepare_tokens import validate


def read_rows(file):
    rows = []
    with file.open(encoding="utf-8-sig") as source:
        for i, line in enumerate(source, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not all(isinstance(row.get(k), str) and row[k].strip() for k in ("problem", "solution")):
                raise ValueError(f"{file}:{i}: expected nonempty problem and solution strings")
            rows.append({"prompt": [{"role": "system", "content": PROMPTS["system"]},
                                    {"role": "user", "content": row["problem"]}],
                         "solution": row["solution"]})
    if not rows:
        raise ValueError("No training examples")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--model", default="training/updated_model")
    parser.add_argument("--output", type=Path, default=Path("training/trained_lora_adapter/run"))
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--generations", type=int, default=6)
    parser.add_argument("--accumulation", type=int, default=10)
    parser.add_argument("--completion-length", type=int, default=2048)
    parser.add_argument("--max-feedback", type=int, default=6)
    parser.add_argument("--validate-data", action="store_true")
    args = parser.parse_args()
    rows = read_rows(args.data)
    print(f"Loaded {len(rows)} examples")
    if args.validate_data:
        return
    if args.output.exists():
        parser.error("Choose a new output directory to preserve previous adapters")
    if args.generations < 2 or min(args.steps, args.accumulation, args.completion_length, args.max_feedback) < 1:
        parser.error("Use at least two generations and positive training limits")
    if int(os.getenv("WORLD_SIZE", "1")) != 1:
        parser.error("This recipe computes length rewards on one local group. Use one process.")

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from trl import GRPOConfig, GRPOTrainer
    from trainer import InteractiveGRPOTrainer
    from rewards import length_reward

    if not hasattr(GRPOTrainer, "_generate_and_score_completions"):
        raise RuntimeError("Incompatible TRL generation API")
    set_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    validate(tokenizer)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16,
                                                attn_implementation="sdpa")
    if model.get_input_embeddings().num_embeddings != len(tokenizer):
        raise ValueError("Base model and tokenizer vocabulary sizes differ")
    adapter = LoraConfig(task_type="CAUSAL_LM", r=16, lora_alpha=8,
                         lora_dropout=0.1, target_modules=["q_proj", "v_proj"])
    config = GRPOConfig(
        output_dir=str(args.output), max_steps=args.steps, seed=42, bf16=True,
        use_vllm=False, num_generations=args.generations,
        per_device_train_batch_size=args.generations,
        gradient_accumulation_steps=args.accumulation, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        learning_rate=1e-5, lr_scheduler_type="cosine_with_min_lr",
        lr_scheduler_kwargs={"min_lr_rate": 0.1}, warmup_ratio=0.03,
        max_prompt_length=4096, max_completion_length=args.completion_length,
        temperature=1.0, remove_unused_columns=False, report_to="none",
        save_steps=100, save_total_limit=1, logging_steps=1, push_to_hub=False,
    )
    trainer = InteractiveGRPOTrainer(
        model=model, processing_class=tokenizer, args=config, peft_config=adapter,
        reward_funcs=[length_reward], train_dataset=Dataset.from_list(rows),
    )
    trainer.max_feedback = args.max_feedback
    trainer.train()
    trainer.save_model(str(args.output))
    tokenizer.save_pretrained(args.output)
    check(args.output)


if __name__ == "__main__":
    main()

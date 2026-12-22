"""Create the extended base model used for both training and inference."""
import argparse
from pathlib import Path

TOKENS = ["<reasoning_feedback>", "</reasoning_feedback>"]


def validate(tokenizer):
    for token, expected in zip(TOKENS, [151665, 151666]):
        if tokenizer.encode(token, add_special_tokens=False) != [expected]:
            raise ValueError(f"{token} must have ID {expected} for the reference 7B tokenizer")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B")
    parser.add_argument("--output", type=Path, default=Path("training/updated_model"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output directory")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.base)
    # Preserve tags in TRL's skip_special_tokens=True reward decoding.
    if tokenizer.add_tokens(TOKENS) != 2:
        raise ValueError("Expected an unmodified base tokenizer")
    validate(tokenizer)
    model = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.bfloat16)
    model.resize_token_embeddings(len(tokenizer), mean_resizing=False)
    with torch.no_grad():
        weights = model.get_input_embeddings().weight
        weights[-2:] = weights[:-2].mean(dim=0)
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    validate(AutoTokenizer.from_pretrained(args.output))


if __name__ == "__main__":
    main()

"""Export a standalone backbone from the extended base and a trained LoRA."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from check_adapter import check
from prepare_tokens import validate


def merge(base, adapter, output, device):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    check(adapter)
    for directory, name in [(adapter, "adapter_config.json"), (base, "config.json")]:
        if not (directory / name).is_file():
            raise FileNotFoundError(directory / name)

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    validate(tokenizer)
    model = AutoModelForCausalLM.from_pretrained(
        base, torch_dtype=torch.bfloat16, device_map={"": device}, local_files_only=True
    )
    if model.get_input_embeddings().num_embeddings != len(tokenizer):
        raise ValueError("Extended base and tokenizer vocabulary sizes differ")
    wrapped = PeftModel.from_pretrained(model, adapter, local_files_only=True)
    merged = wrapped.merge_and_unload(safe_merge=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staging = Path(tmp) / "model"
        merged.save_pretrained(staging, safe_serialization=True)
        tokenizer.save_pretrained(staging)
        validate(AutoTokenizer.from_pretrained(staging, local_files_only=True))
        if not any(staging.glob("model*.safetensors")) or (staging / "adapter_config.json").exists():
            raise ValueError("Expected a standalone model export")
        staging.rename(output)
    print(f"Merged backbone saved to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("training/updated_model"))
    parser.add_argument("--adapter", type=Path, default=Path("training/trained_lora_adapter/paper"))
    parser.add_argument("--output", type=Path, default=Path("training/merged_model"))
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    try:
        merge(args.base, args.adapter, args.output, args.device)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

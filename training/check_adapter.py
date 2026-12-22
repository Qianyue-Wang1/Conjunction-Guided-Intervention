"""Inspect LoRA tensor headers without loading weights onto a GPU."""
import argparse
import json
from pathlib import Path


def check(path):
    file = Path(path) / "adapter_model.safetensors"
    with file.open("rb") as stream:
        size = int.from_bytes(stream.read(8), "little")
        if not 0 < size <= min(100_000_000, file.stat().st_size - 8):
            raise ValueError("Invalid safetensors header size")
        header = json.loads(stream.read(size))
    keys = set(header) - {"__metadata__"}
    if not keys:
        raise ValueError(f"{file}: metadata only, no LoRA tensors")
    for side in ("lora_A", "lora_B"):
        if not any(side in key for key in keys):
            raise ValueError(f"Missing {side} weights")
    for key in keys:
        start, end = header[key]["data_offsets"]
        if not 0 <= start < end <= file.stat().st_size - 8 - size:
            raise ValueError(f"Invalid tensor bounds: {key}")
    print(f"{file}: {len(keys)} tensor entries")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory")
    try:
        check(parser.parse_args().directory)
    except (ValueError, OSError) as error:
        parser.error(str(error))

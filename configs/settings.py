import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = os.getenv("MODEL_PATH", str(ROOT / "training/updated_model"))
LORA = os.getenv("LORA_PATH")
TARGET_URL = os.getenv("TARGET_URL", "http://127.0.0.1:7107/generate")
JUDGE_URL = os.getenv("JUDGE_URL", "http://127.0.0.1:7022/v1/chat/completions")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "judge")
FEEDBACK = ROOT / "prompts/feedback3.json"

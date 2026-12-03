"""Lumi milestone 0: fixed local inference configuration."""
from __future__ import annotations

import os

MODEL = "qwen3.5:9b-q4_K_M"
HOST = "http://127.0.0.1:11434"


def context_length() -> int:
    return max(4096, min(32768, int(os.environ.get("JARVIS_NUM_CTX", "8192"))))


def require_model(model: str) -> None:
    if model != MODEL:
        raise ValueError(f"Lumi only permits the local model {MODEL}; got {model!r}")

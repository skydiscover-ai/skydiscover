"""Swap candidates into a live vLLM or SGLang engine and measure each in seconds."""

from pathlib import Path

REPO = Path(__file__).resolve().parents[3]  # engines and builds import this package from here

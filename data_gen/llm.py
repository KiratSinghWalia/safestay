
import os
from pathlib import Path

import anthropic
from dotenv import load_dotenv

# Load .env from the project root
ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def call_llm(prompt: str, card: dict | None = None) -> str:
    api_key = os.getenv("ANTHROPIC_API_KEY")

    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY not found")

    client = anthropic.Anthropic(api_key=api_key)

    resp = client.messages.create(
        model=os.getenv("LLM_MODEL", "claude-haiku-5-5"),
        max_tokens=12000,
        messages=[{"role": "user", "content": prompt}],
    )

    text_blocks = [
        block.text
        for block in resp.content
        if getattr(block, "type", None) == "text"
    ]

    if not text_blocks:
        raise RuntimeError(
            f"No text returned. Stop reason: {resp.stop_reason}"
        )

    return "\n".join(text_blocks)
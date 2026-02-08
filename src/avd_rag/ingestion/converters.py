from __future__ import annotations
from pathlib import Path
from typing import Tuple

def to_markdown_from_text(text: str, title: str) -> str:
    lines = [f"# {title}", ""]
    lines.extend(text.splitlines())
    return "\n".join(lines).rstrip() + "\n"

def to_markdown_from_code(code: str, title: str, language: str = "python") -> str:
    return f"# {title}\n\n```{language}\n{code}\n```\n"

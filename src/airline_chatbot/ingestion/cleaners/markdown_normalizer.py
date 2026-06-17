from __future__ import annotations

import re


def normalize_to_markdown(raw_text: str, *, title: str) -> str:
    lines = [line.strip() for line in raw_text.splitlines()]
    clean_lines = [line for line in lines if line]
    body = "\n\n".join(clean_lines)
    body = re.sub(r"\n{3,}", "\n\n", body)
    if not body:
        return ""

    normalized_title = title.strip() or "Dokument"
    return f"# {normalized_title}\n\n{body}".strip()

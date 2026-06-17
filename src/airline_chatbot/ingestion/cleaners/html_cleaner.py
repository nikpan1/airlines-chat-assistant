from __future__ import annotations

import re


def clean_html_text(raw_text: str) -> str:
    text = raw_text.replace("\u00a0", " ")
    text = re.sub(r"(?im)^(cookie|privacy|accept all|zarzadzaj zgodami).*?$", "", text)
    text = re.sub(r"(?im)^(menu|navigation|skip to content).*?$", "", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

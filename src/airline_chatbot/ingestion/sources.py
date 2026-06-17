from __future__ import annotations

from pathlib import Path
from typing import Any

from airline_chatbot.ingestion.models import SourceConfig

REQUIRED_FIELDS = {
    "id",
    "airline_name",
    "source_url",
    "source_type",
    "language",
    "enabled",
}
ALLOWED_TYPES = {"html", "pdf"}


def load_sources(file_path: str) -> list[SourceConfig]:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Sources manifest not found: {path}")

    raw_content = path.read_text(encoding="utf-8")
    payload = _parse_yaml(raw_content)
    if isinstance(payload, dict):
        records = payload.get("sources", [])
    else:
        records = payload

    if not isinstance(records, list):
        raise ValueError("Sources manifest must define a list under 'sources'")

    sources: list[SourceConfig] = []
    seen_ids: set[str] = set()
    for index, item in enumerate(records):
        if not isinstance(item, dict):
            raise ValueError(f"Source entry at index {index} must be an object")

        missing = REQUIRED_FIELDS - set(item.keys())
        if missing:
            fields = ", ".join(sorted(missing))
            raise ValueError(
                f"Source entry '{item.get('id', index)}' misses fields: {fields}"
            )

        source_type = str(item["source_type"]).strip().lower()
        if source_type not in ALLOWED_TYPES:
            raise ValueError(
                f"Source '{item['id']}' has invalid source_type='{source_type}'",
            )

        source_id = str(item["id"]).strip()
        if source_id in seen_ids:
            raise ValueError(f"Duplicate source id: {source_id}")
        seen_ids.add(source_id)

        sources.append(
            SourceConfig(
                id=source_id,
                airline_name=str(item["airline_name"]).strip(),
                source_url=str(item["source_url"]).strip(),
                source_type=source_type,
                language=str(item.get("language", "pl")).strip().lower(),
                enabled=bool(item.get("enabled", True)),
                notes=_optional_str(item.get("notes")),
            ),
        )

    return sources


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    return text


def _parse_yaml(raw_content: str) -> Any:
    try:
        import yaml  # type: ignore

        return yaml.safe_load(raw_content) or {}
    except ModuleNotFoundError:
        return _parse_yaml_subset(raw_content)


def _parse_yaml_subset(raw_content: str) -> dict[str, list[dict[str, Any]]]:
    # Minimal parser supporting current manifest shape:
    # sources:\n  - key: value\n    key2: value2
    sources: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None

    for raw_line in raw_content.splitlines():
        line = raw_line.rstrip()
        if not line or line.lstrip().startswith("#"):
            continue

        stripped = line.strip()
        if stripped == "sources:":
            continue

        if stripped.startswith("- "):
            if current:
                sources.append(current)
            current = {}
            remainder = stripped[2:].strip()
            if remainder:
                key, value = _split_key_value(remainder)
                current[key] = _parse_scalar(value)
            continue

        if current is None:
            continue

        if ":" in stripped:
            key, value = _split_key_value(stripped)
            current[key] = _parse_scalar(value)

    if current:
        sources.append(current)

    return {"sources": sources}


def _split_key_value(item: str) -> tuple[str, str]:
    key, value = item.split(":", 1)
    return key.strip(), value.strip()


def _parse_scalar(value: str) -> Any:
    lowered = value.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    if value.startswith('"') and value.endswith('"'):
        return value[1:-1]
    if value.startswith("'") and value.endswith("'"):
        return value[1:-1]
    return value

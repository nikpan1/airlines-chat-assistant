from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    openai_api_key: str
    llm_provider: str = "openai"
    openai_chat_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"
    chroma_persist_dir: str = ".chroma"
    chroma_collection: str = "airline_rules"
    chunk_size: int = 1000
    chunk_overlap: int = 150
    top_k: int = 4
    top_k_retrieval: int = 40
    top_k_context: int = 5
    score_threshold: float = 0.35
    data_sources_file: str = "data/sources.yaml"
    raw_data_dir: str = "data/raw"
    processed_data_dir: str = "data/processed"
    ingest_timeout_seconds: int = 20
    ingest_max_retries: int = 2
    ingest_playwright_timeout_ms: int = 45000
    ingest_playwright_headless: bool = True
    ingest_playwright_locale: str = "pl-PL"
    ingest_playwright_browser: str = "chromium"

    @classmethod
    def from_env(cls) -> "Settings":
        _load_dotenv_file()

        llm_provider = os.getenv("LLM_PROVIDER", "openai").strip().lower()
        openai_api_key = os.getenv("OPENAI_API_KEY", "").strip()

        if llm_provider == "openai" and not openai_api_key:
            raise ValueError("OPENAI_API_KEY is required when LLM_PROVIDER=openai")

        chunk_size = _read_int("CHUNK_SIZE", default=1000)
        chunk_overlap = _read_int("CHUNK_OVERLAP", default=150)
        top_k = _read_int("TOP_K", default=4)
        top_k_retrieval = _read_int("TOP_K_RETRIEVAL", default=max(40, top_k))
        top_k_context = _read_int("TOP_K_CONTEXT", default=min(5, top_k_retrieval))
        score_threshold = _read_float("SCORE_THRESHOLD", default=0.35)
        ingest_timeout_seconds = _read_int("INGEST_TIMEOUT_SECONDS", default=20)
        ingest_max_retries = _read_int("INGEST_MAX_RETRIES", default=2)
        ingest_playwright_timeout_ms = _read_int(
            "INGEST_PLAYWRIGHT_TIMEOUT_MS", default=45000
        )
        ingest_playwright_headless = _read_bool(
            "INGEST_PLAYWRIGHT_HEADLESS", default=True
        )
        ingest_playwright_locale = os.getenv(
            "INGEST_PLAYWRIGHT_LOCALE", "pl-PL"
        ).strip()
        ingest_playwright_browser = (
            os.getenv("INGEST_PLAYWRIGHT_BROWSER", "chromium").strip().lower()
        )

        if chunk_size <= 0:
            raise ValueError("CHUNK_SIZE must be greater than 0")
        if chunk_overlap < 0:
            raise ValueError("CHUNK_OVERLAP cannot be negative")
        if chunk_overlap >= chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        if top_k <= 0:
            raise ValueError("TOP_K must be greater than 0")
        if top_k_retrieval <= 0:
            raise ValueError("TOP_K_RETRIEVAL must be greater than 0")
        if top_k_context <= 0:
            raise ValueError("TOP_K_CONTEXT must be greater than 0")
        if top_k_context > top_k_retrieval:
            raise ValueError("TOP_K_CONTEXT cannot be greater than TOP_K_RETRIEVAL")
        if ingest_timeout_seconds <= 0:
            raise ValueError("INGEST_TIMEOUT_SECONDS must be greater than 0")
        if ingest_max_retries < 0:
            raise ValueError("INGEST_MAX_RETRIES cannot be negative")
        if ingest_playwright_timeout_ms <= 0:
            raise ValueError("INGEST_PLAYWRIGHT_TIMEOUT_MS must be greater than 0")
        if not ingest_playwright_locale:
            raise ValueError("INGEST_PLAYWRIGHT_LOCALE cannot be empty")
        if ingest_playwright_browser not in {"chromium", "firefox", "webkit"}:
            raise ValueError(
                "INGEST_PLAYWRIGHT_BROWSER must be one of: chromium, firefox, webkit"
            )

        return cls(
            openai_api_key=openai_api_key,
            llm_provider=llm_provider,
            openai_chat_model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini").strip(),
            openai_embedding_model=os.getenv(
                "OPENAI_EMBEDDING_MODEL",
                "text-embedding-3-small",
            ).strip(),
            chroma_persist_dir=os.getenv("CHROMA_PERSIST_DIR", ".chroma").strip(),
            chroma_collection=os.getenv("CHROMA_COLLECTION", "airline_rules").strip(),
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            top_k=top_k,
            top_k_retrieval=top_k_retrieval,
            top_k_context=top_k_context,
            score_threshold=score_threshold,
            data_sources_file=os.getenv(
                "DATA_SOURCES_FILE", "data/sources.yaml"
            ).strip(),
            raw_data_dir=os.getenv("RAW_DATA_DIR", "data/raw").strip(),
            processed_data_dir=os.getenv(
                "PROCESSED_DATA_DIR", "data/processed"
            ).strip(),
            ingest_timeout_seconds=ingest_timeout_seconds,
            ingest_max_retries=ingest_max_retries,
            ingest_playwright_timeout_ms=ingest_playwright_timeout_ms,
            ingest_playwright_headless=ingest_playwright_headless,
            ingest_playwright_locale=ingest_playwright_locale,
            ingest_playwright_browser=ingest_playwright_browser,
        )


def _read_int(name: str, default: int) -> int:
    raw_value = os.getenv(name)
    if raw_value is None or raw_value.strip() == "":
        return default

    try:
        return int(raw_value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc


def _read_float(name: str, default: float) -> float:
    raw_value = os.getenv(name)
    if raw_value is None or raw_value.strip() == "":
        return default

    try:
        return float(raw_value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a float") from exc


def _read_bool(name: str, default: bool) -> bool:
    raw_value = os.getenv(name)
    if raw_value is None or raw_value.strip() == "":
        return default

    normalized = raw_value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False

    raise ValueError(f"{name} must be a boolean (true/false)")


def _load_dotenv_file(env_path: str = ".env") -> None:
    if not os.path.exists(env_path):
        return

    with open(env_path, "r", encoding="utf-8") as env_file:
        for line in env_file:
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue

            key, value = stripped.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")

            if key and key not in os.environ:
                os.environ[key] = value

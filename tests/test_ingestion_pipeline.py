from __future__ import annotations

import json
from pathlib import Path

from airline_chatbot.config import Settings
from airline_chatbot.ingestion.models import SourceDocument
from airline_chatbot.ingestion.pipeline import IngestionPipeline, _quality_gate


def test_quality_gate_blocks_waf_content() -> None:
    markdown = (
        "# Untitled\n\nAccess to the website has been blocked due to security policy."
    )

    is_valid, reason = _quality_gate(markdown)

    assert is_valid is False
    assert reason == "blocked_content"


def test_quality_gate_blocks_navigation_boilerplate() -> None:
    markdown = """# Centrum pomocy

Przejdź do głównej treści
W czym możemy pomóc?
Polecane tematy
Logowanie
Przejdź do menu głównego
Potrzebujesz więcej pomocy?
"""

    is_valid, reason = _quality_gate(markdown)

    assert is_valid is False
    assert reason == "navigation_boilerplate"


def test_quality_gate_keeps_substantive_content_with_some_navigation() -> None:
    markdown = """# Ogolne warunki przewozu

Przejdź do głównej treści
Ogólne warunki przewozu pasażerów i bagażu
Artykuł 1 Definicje
Artykuł 2 Zastosowanie
Artykuł 3 Taryfy i opłaty
Artykuł 4 Odprawa
Artykuł 5 Bagaż rejestrowany i podręczny
Artykuł 6 Odpowiedzialność przewoźnika
Artykuł 7 Procedura reklamacyjna
Artykuł 8 Postanowienia końcowe
"""

    is_valid, reason = _quality_gate(markdown)

    assert is_valid is True
    assert reason == "ok"


def test_clean_skips_blocked_raw_document(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    airline_dir = raw_dir / "lot"
    airline_dir.mkdir(parents=True)
    processed_dir = tmp_path / "processed"

    blocked_document = SourceDocument(
        document_id="lot_general_conditions_html",
        airline_name="LOT",
        source_url="https://example.com",
        source_title="Untitled",
        raw_text=(
            "Access to the website has been blocked. "
            "Access to the website has been denied due to security policy."
        ),
        clean_markdown="",
        last_updated=None,
        fetched_at="2026-06-18T00:00:00+00:00",
        doc_hash="",
        extra_metadata={
            "source_type": "html",
            "source_id": "lot_general_conditions_html",
        },
    )
    (airline_dir / "lot_general_conditions_html.json").write_text(
        json.dumps(blocked_document.to_dict(), ensure_ascii=True, indent=2),
        encoding="utf-8",
    )

    settings = Settings(
        openai_api_key="test-key",
        llm_provider="openai",
        raw_data_dir=str(raw_dir),
        processed_data_dir=str(processed_dir),
    )
    pipeline = IngestionPipeline(settings)

    summary = pipeline.clean(dry_run=True)

    assert summary.processed_sources == 0
    assert summary.skipped_sources == 1
    assert summary.failed_sources == 0


def test_clean_ignores_pipeline_report_files(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    airline_dir = raw_dir / "lot"
    airline_dir.mkdir(parents=True)
    processed_dir = tmp_path / "processed"

    blocked_document = SourceDocument(
        document_id="lot_ok",
        airline_name="LOT",
        source_url="https://example.com",
        source_title="LOT",
        raw_text=(
            "To jest przykladowa tresc dokumentu regulaminowego z wystarczajaca "
            "dlugoscia, aby przejsc quality gate i zostac policzona jako poprawna."
        ),
        clean_markdown="",
        last_updated=None,
        fetched_at="2026-06-18T00:00:00+00:00",
        doc_hash="",
        extra_metadata={"source_type": "html", "source_id": "lot_ok"},
    )
    (airline_dir / "lot_ok.json").write_text(
        json.dumps(blocked_document.to_dict(), ensure_ascii=True, indent=2),
        encoding="utf-8",
    )
    (raw_dir / "fetch_report.json").write_text(
        json.dumps({"stage": "fetch", "sources": []}, ensure_ascii=True, indent=2),
        encoding="utf-8",
    )

    settings = Settings(
        openai_api_key="test-key",
        llm_provider="openai",
        raw_data_dir=str(raw_dir),
        processed_data_dir=str(processed_dir),
    )
    pipeline = IngestionPipeline(settings)

    summary = pipeline.clean(dry_run=True)

    assert summary.processed_sources == 1
    assert summary.skipped_sources == 0
    assert summary.failed_sources == 0

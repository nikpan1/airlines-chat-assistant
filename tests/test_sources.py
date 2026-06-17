from __future__ import annotations

from pathlib import Path

from airline_chatbot.ingestion.sources import load_sources


def test_load_sources_reads_yaml_manifest(tmp_path: Path) -> None:
    manifest = tmp_path / "sources.yaml"
    manifest.write_text(
        """
sources:
  - id: lot_terms
    airline_name: LOT
    source_url: https://example.com/lot
    source_type: html
    language: pl
    enabled: true
    notes: test source
""".strip(),
        encoding="utf-8",
    )

    sources = load_sources(str(manifest))

    assert len(sources) == 1
    assert sources[0].id == "lot_terms"
    assert sources[0].airline_name == "LOT"
    assert sources[0].source_type == "html"
    assert sources[0].enabled is True

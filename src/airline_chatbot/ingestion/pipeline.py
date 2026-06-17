from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from airline_chatbot.config import Settings
from airline_chatbot.ingestion.cleaners.html_cleaner import clean_html_text
from airline_chatbot.ingestion.cleaners.markdown_normalizer import normalize_to_markdown
from airline_chatbot.ingestion.fetchers.html_fetcher import FetchedHTML, HtmlFetcher
from airline_chatbot.ingestion.fetchers.pdf_fetcher import FetchedPDF, PdfFetcher
from airline_chatbot.ingestion.models import SourceConfig, SourceDocument
from airline_chatbot.ingestion.sources import load_sources

MIN_TEXT_LENGTH = 120
SHORT_NAVIGATION_TEXT_LENGTH = 1400
BLOCKED_PHRASES = (
    "access to the website has been blocked",
    "access denied",
    "denied due to security policy",
    "security operation center",
    "attention required",
    "verify you are human",
    "captcha",
    "bot protection",
    "cloudflare",
)
NAVIGATION_BOILERPLATE_MARKERS = (
    "przejdź do głównej treści",
    "przejdź do głównej zawartości",
    "przejdź do",
    "w czym możemy pomóc",
    "polecane tematy",
    "potrzebujesz więcej pomocy",
    "logowanie",
    "wyszukiwanie lotu",
    "często zadawane pytania",
    "portal myryanair",
    "skip to main content",
)


@dataclass(frozen=True)
class PipelineSummary:
    processed_sources: int = 0
    written_files: int = 0
    skipped_sources: int = 0
    failed_sources: int = 0
    report_path: str | None = None


class IngestionPipeline:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._html_fetcher = HtmlFetcher(
            timeout_ms=settings.ingest_playwright_timeout_ms,
            max_retries=settings.ingest_max_retries,
            headless=settings.ingest_playwright_headless,
            locale=settings.ingest_playwright_locale,
            browser=settings.ingest_playwright_browser,
        )
        self._pdf_fetcher = PdfFetcher(
            timeout_ms=settings.ingest_playwright_timeout_ms,
            max_retries=settings.ingest_max_retries,
            headless=settings.ingest_playwright_headless,
            locale=settings.ingest_playwright_locale,
            browser=settings.ingest_playwright_browser,
        )
        self._raw_dir = Path(settings.raw_data_dir)
        self._processed_dir = Path(settings.processed_data_dir)

    def fetch(
        self,
        *,
        airline_name: str | None = None,
        dry_run: bool = False,
        verbose: bool = False,
    ) -> PipelineSummary:
        sources = self._load_filtered_sources(airline_name=airline_name)
        summary = PipelineSummary()
        reports: list[dict[str, Any]] = []

        for source in sources:
            report: dict[str, Any] = {
                "source_id": source.id,
                "airline_name": source.airline_name,
                "source_url": source.source_url,
                "source_type": source.source_type,
                "status": "failed",
                "error_type": None,
                "error_message": None,
                "http_status": None,
                "final_url": None,
                "content_length": None,
            }

            try:
                document, snapshot_name, snapshot_bytes, fetch_meta = (
                    self._fetch_source(source)
                )
                report.update(
                    {
                        "status": "success",
                        "http_status": fetch_meta["http_status"],
                        "final_url": fetch_meta["final_url"],
                        "content_length": fetch_meta["content_length"],
                    },
                )
                if verbose:
                    print(
                        f"[fetch] {source.airline_name}: {source.source_url} "
                        f"status={fetch_meta['http_status']} bytes={fetch_meta['content_length']}",
                    )

                if dry_run:
                    summary = _add_summary(summary, processed=1)
                    reports.append(report)
                    continue

                airline_dir = self._raw_dir / _slugify(source.airline_name)
                airline_dir.mkdir(parents=True, exist_ok=True)
                snapshot_path = airline_dir / snapshot_name
                snapshot_path.write_bytes(snapshot_bytes)

                document_path = airline_dir / f"{source.id}.json"
                metadata = {
                    **document.extra_metadata,
                    "source_file": str(snapshot_path),
                    "source_id": source.id,
                    "source_type": source.source_type,
                    "language": source.language,
                    "http_status": fetch_meta["http_status"],
                    "final_url": fetch_meta["final_url"],
                    "content_length": fetch_meta["content_length"],
                }
                document_with_snapshot = SourceDocument(
                    document_id=document.document_id,
                    airline_name=document.airline_name,
                    source_url=document.source_url,
                    source_title=document.source_title,
                    raw_text=document.raw_text,
                    clean_markdown=document.clean_markdown,
                    last_updated=document.last_updated,
                    fetched_at=document.fetched_at,
                    doc_hash=document.doc_hash,
                    extra_metadata=metadata,
                )
                document_path.write_text(
                    json.dumps(
                        document_with_snapshot.to_dict(), ensure_ascii=True, indent=2
                    ),
                    encoding="utf-8",
                )
                summary = _add_summary(summary, processed=1, written=2)
            except Exception as exc:
                report.update(
                    {
                        "status": "failed",
                        "error_type": exc.__class__.__name__,
                        "error_message": str(exc),
                    },
                )
                if verbose:
                    print(f"[fetch][error] {source.airline_name}:{source.id} -> {exc}")
                summary = _add_summary(summary, failed=1)

            reports.append(report)

        if dry_run:
            return summary

        report_path = self._write_stage_report("fetch", reports)
        return _set_report_path(summary, report_path)

    def clean(
        self,
        *,
        airline_name: str | None = None,
        dry_run: bool = False,
        verbose: bool = False,
    ) -> PipelineSummary:
        raw_documents = self._read_raw_documents(airline_name=airline_name)
        summary = PipelineSummary()
        reports: list[dict[str, Any]] = []

        for document in raw_documents:
            report: dict[str, Any] = {
                "source_id": str(
                    document.extra_metadata.get("source_id", document.document_id)
                ),
                "airline_name": document.airline_name,
                "source_url": document.source_url,
                "status": "failed",
                "quality_gate": None,
                "markdown_length": 0,
                "error_type": None,
                "error_message": None,
            }

            try:
                source_type = str(document.extra_metadata.get("source_type", "html"))
                if source_type == "html":
                    cleaned_text = clean_html_text(document.raw_text)
                else:
                    cleaned_text = document.raw_text.strip()

                markdown = normalize_to_markdown(
                    cleaned_text, title=document.source_title
                )
                report["markdown_length"] = len(markdown)

                quality_status, quality_reason = _quality_gate(markdown)
                report["quality_gate"] = quality_reason
                if not quality_status:
                    report["status"] = "skipped"
                    if verbose:
                        print(
                            f"[clean][skip] {document.airline_name}:{document.document_id} "
                            f"reason={quality_reason}",
                        )
                    summary = _add_summary(summary, skipped=1)
                    reports.append(report)
                    continue

                doc_hash = _sha256(markdown)
                processed_document = SourceDocument(
                    document_id=document.document_id,
                    airline_name=document.airline_name,
                    source_url=document.source_url,
                    source_title=document.source_title,
                    raw_text=document.raw_text,
                    clean_markdown=markdown,
                    last_updated=document.last_updated,
                    fetched_at=document.fetched_at,
                    doc_hash=doc_hash,
                    extra_metadata=document.extra_metadata,
                )

                if verbose:
                    print(f"[clean] {document.airline_name}: {document.document_id}")

                if dry_run:
                    report["status"] = "success"
                    summary = _add_summary(summary, processed=1)
                    reports.append(report)
                    continue

                airline_dir = self._processed_dir / _slugify(document.airline_name)
                airline_dir.mkdir(parents=True, exist_ok=True)
                markdown_path = airline_dir / f"{document.document_id}.md"
                json_path = airline_dir / f"{document.document_id}.json"

                markdown_path.write_text(markdown, encoding="utf-8")
                enriched_payload = processed_document.to_dict()
                enriched_payload["extra_metadata"] = {
                    **processed_document.extra_metadata,
                    "source_file": str(markdown_path),
                }
                json_path.write_text(
                    json.dumps(enriched_payload, ensure_ascii=True, indent=2),
                    encoding="utf-8",
                )

                report["status"] = "success"
                summary = _add_summary(summary, processed=1, written=2)
            except Exception as exc:
                report.update(
                    {
                        "status": "failed",
                        "error_type": exc.__class__.__name__,
                        "error_message": str(exc),
                    },
                )
                if verbose:
                    print(
                        f"[clean][error] {document.airline_name}:{document.document_id} -> {exc}"
                    )
                summary = _add_summary(summary, failed=1)

            reports.append(report)

        if dry_run:
            return summary

        report_path = self._write_stage_report("clean", reports)
        return _set_report_path(summary, report_path)

    def run_all(
        self,
        *,
        airline_name: str | None = None,
        dry_run: bool = False,
        verbose: bool = False,
    ) -> dict[str, PipelineSummary]:
        fetch_summary = self.fetch(
            airline_name=airline_name,
            dry_run=dry_run,
            verbose=verbose,
        )
        clean_summary = self.clean(
            airline_name=airline_name,
            dry_run=dry_run,
            verbose=verbose,
        )
        return {"fetch": fetch_summary, "clean": clean_summary}

    def write_run_report(
        self,
        *,
        command: str,
        summaries: dict[str, dict[str, Any]],
        airline_name: str | None,
        dry_run: bool,
    ) -> str:
        report = {
            "command": command,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "airline_name": airline_name,
            "dry_run": dry_run,
            "stages": summaries,
        }
        target = self._processed_dir / "pipeline_run_report.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(report, ensure_ascii=True, indent=2), encoding="utf-8"
        )
        return str(target)

    def _load_filtered_sources(self, *, airline_name: str | None) -> list[SourceConfig]:
        sources = load_sources(self._settings.data_sources_file)
        enabled_sources = [item for item in sources if item.enabled]

        if not airline_name:
            return enabled_sources

        target = airline_name.strip().lower()
        return [item for item in enabled_sources if item.airline_name.lower() == target]

    def _fetch_source(
        self,
        source: SourceConfig,
    ) -> tuple[SourceDocument, str, bytes, dict[str, Any]]:
        if source.source_type == "html":
            fetched = self._html_fetcher.fetch(source.source_url)
            snapshot_name = f"{source.id}.html"
        elif source.source_type == "pdf":
            fetched = self._pdf_fetcher.fetch(source.source_url)
            snapshot_name = f"{source.id}.pdf"
        else:
            raise ValueError(f"Unsupported source_type: {source.source_type}")

        document = SourceDocument(
            document_id=source.id,
            airline_name=source.airline_name,
            source_url=source.source_url,
            source_title=fetched.source_title,
            raw_text=fetched.extracted_text,
            clean_markdown="",
            last_updated=fetched.last_updated,
            fetched_at=fetched.fetched_at,
            doc_hash="",
            extra_metadata={"notes": source.notes or ""},
        )

        fetch_meta = _fetch_metadata(fetched)
        return document, snapshot_name, fetched.raw_snapshot, fetch_meta

    def _read_raw_documents(self, *, airline_name: str | None) -> list[SourceDocument]:
        if not self._raw_dir.exists():
            return []

        documents: list[SourceDocument] = []
        for file_path in sorted(self._raw_dir.rglob("*.json")):
            if file_path.name.endswith("_report.json"):
                continue

            payload = json.loads(file_path.read_text(encoding="utf-8"))
            if not _looks_like_source_document(payload):
                continue

            document = SourceDocument.from_dict(payload)
            if (
                airline_name
                and document.airline_name.lower() != airline_name.strip().lower()
            ):
                continue
            documents.append(document)

        return documents

    def _write_stage_report(self, stage: str, reports: list[dict[str, Any]]) -> str:
        if stage == "fetch":
            report_path = self._raw_dir / "fetch_report.json"
        else:
            report_path = self._processed_dir / "clean_report.json"

        report_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "stage": stage,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "sources_total": len(reports),
            "sources_success": sum(
                1 for item in reports if item["status"] == "success"
            ),
            "sources_skipped": sum(
                1 for item in reports if item["status"] == "skipped"
            ),
            "sources_failed": sum(1 for item in reports if item["status"] == "failed"),
            "sources": reports,
        }
        report_path.write_text(
            json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8"
        )
        return str(report_path)


def _slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _add_summary(
    summary: PipelineSummary,
    *,
    processed: int = 0,
    written: int = 0,
    skipped: int = 0,
    failed: int = 0,
) -> PipelineSummary:
    return PipelineSummary(
        processed_sources=summary.processed_sources + processed,
        written_files=summary.written_files + written,
        skipped_sources=summary.skipped_sources + skipped,
        failed_sources=summary.failed_sources + failed,
        report_path=summary.report_path,
    )


def _set_report_path(summary: PipelineSummary, report_path: str) -> PipelineSummary:
    return PipelineSummary(
        processed_sources=summary.processed_sources,
        written_files=summary.written_files,
        skipped_sources=summary.skipped_sources,
        failed_sources=summary.failed_sources,
        report_path=report_path,
    )


def _quality_gate(markdown: str) -> tuple[bool, str]:
    lowered = markdown.lower()
    if any(phrase in lowered for phrase in BLOCKED_PHRASES):
        return False, "blocked_content"

    if _is_navigation_boilerplate_heavy(markdown):
        return False, "navigation_boilerplate"

    if len(markdown) < MIN_TEXT_LENGTH:
        return False, "too_short"

    return True, "ok"


def _is_navigation_boilerplate_heavy(markdown: str) -> bool:
    lines = [line.strip().lower() for line in markdown.splitlines() if line.strip()]
    if not lines:
        return False

    content_lines = [line for line in lines if not line.startswith("#")]
    if not content_lines:
        return False

    marker_hits = sum(
        1
        for line in content_lines
        if any(marker in line for marker in NAVIGATION_BOILERPLATE_MARKERS)
    )
    marker_ratio = marker_hits / len(content_lines)

    if marker_hits >= 4 and marker_ratio >= 0.35:
        return True

    if (
        len(markdown) <= SHORT_NAVIGATION_TEXT_LENGTH
        and marker_hits >= 2
        and marker_ratio >= 0.2
    ):
        return True

    return False


def _fetch_metadata(fetched: FetchedHTML | FetchedPDF) -> dict[str, Any]:
    return {
        "http_status": fetched.http_status,
        "final_url": fetched.final_url,
        "content_length": fetched.content_length,
    }


def _looks_like_source_document(payload: Any) -> bool:
    if not isinstance(payload, dict):
        return False

    required_keys = {
        "document_id",
        "airline_name",
        "source_url",
        "raw_text",
        "clean_markdown",
        "doc_hash",
    }
    return required_keys.issubset(set(payload.keys()))

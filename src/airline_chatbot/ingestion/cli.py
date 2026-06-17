from __future__ import annotations

import argparse
from typing import Any

from airline_chatbot.config import Settings
from airline_chatbot.ingestion.pipeline import IngestionPipeline
from airline_chatbot.providers.factory import create_embedding_provider
from airline_chatbot.rag.indexer import ChromaIndexer


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    settings = Settings.from_env()

    if args.command in {"fetch", "clean", "run-all"}:
        pipeline = IngestionPipeline(settings)

        if args.command == "fetch":
            summary = pipeline.fetch(
                airline_name=args.airline,
                dry_run=args.dry_run,
                verbose=args.verbose,
            )
            _print_pipeline_summary("fetch", summary)
            return

        if args.command == "clean":
            summary = pipeline.clean(
                airline_name=args.airline,
                dry_run=args.dry_run,
                verbose=args.verbose,
            )
            _print_pipeline_summary("clean", summary)
            return

        summaries = pipeline.run_all(
            airline_name=args.airline,
            dry_run=args.dry_run,
            verbose=args.verbose,
        )
        stage_payload: dict[str, dict[str, Any]] = {}
        for stage, summary in summaries.items():
            _print_pipeline_summary(stage, summary)

            stage_payload[stage] = {
                "processed": getattr(summary, "processed_sources", 0),
                "written": getattr(summary, "written_files", 0),
                "skipped": getattr(summary, "skipped_sources", 0),
                "failed": getattr(summary, "failed_sources", 0),
                "report_path": getattr(summary, "report_path", None),
            }

        embedding_provider = create_embedding_provider(settings)
        indexer = ChromaIndexer(
            settings=settings, embedding_provider=embedding_provider
        )
        index_summary = indexer.ensure_index(
            airline_name=args.airline, dry_run=args.dry_run
        )
        stage_payload["index"] = index_summary

        print(
            "[index] "
            f"upserted_documents={index_summary.get('upserted_documents', 0)} "
            f"deleted_documents={index_summary.get('deleted_documents', 0)} "
            f"upserted_chunks={index_summary.get('upserted_chunks', 0)}",
        )

        if not args.dry_run:
            run_report = pipeline.write_run_report(
                command="run-all",
                summaries=stage_payload,
                airline_name=args.airline,
                dry_run=args.dry_run,
            )
            print(f"[run-all] report={run_report}")
        return

    embedding_provider = create_embedding_provider(settings)
    indexer = ChromaIndexer(settings=settings, embedding_provider=embedding_provider)
    summary = indexer.ensure_index(airline_name=args.airline, dry_run=args.dry_run)
    print(
        "[index] "
        f"upserted_documents={summary.get('upserted_documents', 0)} "
        f"deleted_documents={summary.get('deleted_documents', 0)} "
        f"upserted_chunks={summary.get('upserted_chunks', 0)}",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Airline ingestion pipeline CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    for command_name in ("fetch", "clean", "index", "run-all"):
        command = subparsers.add_parser(command_name)
        command.add_argument("--airline", type=str, default=None)
        command.add_argument("--dry-run", action="store_true")
        command.add_argument("--verbose", action="store_true")

    return parser


def _print_pipeline_summary(stage: str, summary: object) -> None:
    processed = getattr(summary, "processed_sources", 0)
    written = getattr(summary, "written_files", 0)
    skipped = getattr(summary, "skipped_sources", 0)
    failed = getattr(summary, "failed_sources", 0)
    report_path = getattr(summary, "report_path", None)
    report_suffix = f" report={report_path}" if report_path else ""
    print(
        f"[{stage}] processed={processed} written={written} skipped={skipped} failed={failed}{report_suffix}",
    )


if __name__ == "__main__":
    main()

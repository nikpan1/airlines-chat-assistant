from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean generated ingestion data")
    parser.add_argument(
        "--include-chroma",
        action="store_true",
        help="Also remove local Chroma persistence directory (.chroma)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print files that would be removed without deleting them",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    removed_files = 0
    removed_dirs = 0

    targets = [root / "data" / "raw", root / "data" / "processed"]
    for base_dir in targets:
        if not base_dir.exists():
            continue

        for path in sorted(base_dir.rglob("*")):
            if not path.is_file() or path.name == ".gitkeep":
                continue

            if args.dry_run:
                print(f"[dry-run] remove {path}")
                continue

            path.unlink()
            removed_files += 1

        for path in sorted(base_dir.rglob("*"), reverse=True):
            if not path.is_dir():
                continue

            try:
                has_gitkeep = (path / ".gitkeep").exists()
                is_empty = not any(path.iterdir())
            except FileNotFoundError:
                continue

            if has_gitkeep or not is_empty:
                continue

            if args.dry_run:
                print(f"[dry-run] remove {path}")
                continue

            path.rmdir()
            removed_dirs += 1

    if args.include_chroma:
        chroma_dir = root / ".chroma"
        if chroma_dir.exists():
            if args.dry_run:
                print(f"[dry-run] remove {chroma_dir}")
            else:
                shutil.rmtree(chroma_dir)
                removed_dirs += 1

    if args.dry_run:
        print("Done (dry-run).")
        return

    print(f"Removed files={removed_files} dirs={removed_dirs}")


if __name__ == "__main__":
    main()

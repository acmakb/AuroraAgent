"""CLI utility to recreate the Milvus 2.5 native BM25 collection and re-index local documents.

Usage:
    uv run python scripts/rebuild_knowledge_base.py
    uv run python scripts/rebuild_knowledge_base.py --mode heuristic
    uv run python scripts/rebuild_knowledge_base.py --no-contextual
    uv run python scripts/rebuild_knowledge_base.py --files ies_paper_cn.pdf
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

ROOT_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from dotenv import load_dotenv

load_dotenv(ROOT_DIR / ".env")

from db.database import init_db  # noqa: E402
from rag.ingestion import DocumentIngestionService  # noqa: E402
from rag.milvus_client import MilvusManager  # noqa: E402
from rag.parent_chunk_store import ParentChunkStore  # noqa: E402

SUPPORTED_EXTENSIONS = {".pdf", ".doc", ".docx", ".xls", ".xlsx"}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Rebuild Milvus 2.5 Native Chinese BM25 collection and re-index local documents."
    )
    parser.add_argument(
        "--docs-dir",
        type=Path,
        default=ROOT_DIR / "data" / "documents",
        help="Directory containing source documents.",
    )
    parser.add_argument(
        "--files",
        nargs="*",
        default=None,
        help="Optional specific filenames to index (default: all non-tmp supported files in docs-dir).",
    )
    parser.add_argument(
        "--no-contextual",
        action="store_true",
        help="Disable Anthropic Contextual Retrieval enrichment during re-indexing.",
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "llm", "heuristic"],
        default=None,
        help="Contextual Retrieval mode override (default: env CONTEXTUAL_RETRIEVAL_MODE).",
    )
    parser.add_argument(
        "--collection",
        type=str,
        default=None,
        help="Optional Milvus collection name override.",
    )
    args = parser.parse_args()

    init_db()
    docs_dir: Path = args.docs_dir
    if not docs_dir.exists():
        print(f"ERROR: Documents directory not found: {docs_dir}")
        return 1

    if args.files:
        target_files = [docs_dir / name for name in args.files]
    else:
        target_files = sorted(
            p
            for p in docs_dir.iterdir()
            if p.is_file()
            and p.suffix.lower() in SUPPORTED_EXTENSIONS
            and not p.name.lower().startswith("tmp_")
        )

    if not target_files:
        print(f"No supported documents found in {docs_dir}")
        return 1

    mgr = MilvusManager(collection_name=args.collection)
    parent_store = ParentChunkStore()
    service = DocumentIngestionService(milvus_manager=mgr, parent_chunk_store=parent_store)

    print(f"[1/2] Recreating Milvus 2.5 Native BM25 collection '{mgr.collection_name}'...")
    mgr.recreate_collection()
    print(f"      Native BM25 enabled: {mgr.supports_native_bm25(refresh=True)}")

    contextual_enabled = not args.no_contextual
    print(
        f"[2/2] Indexing {len(target_files)} document(s) "
        f"(contextual_enabled={contextual_enabled}, mode={args.mode or 'env'})..."
    )

    overall_start = time.perf_counter()
    for path in target_files:
        if not path.is_file():
            print(f"  - SKIP missing file: {path}")
            continue
        t0 = time.perf_counter()
        job = service.run_ingestion_sync(
            path,
            path.name,
            created_by="cli_rebuild",
            contextual_enabled=contextual_enabled,
            contextual_mode=args.mode,
        )
        elapsed = time.perf_counter() - t0
        if job.get("status") == "completed":
            print(
                f"  - OK {path.name}: {job['leaf_chunks']} leaf chunks, "
                f"{job['parent_chunks']} parent chunks ({elapsed:.2f}s)"
            )
        else:
            print(f"  - FAIL {path.name}: {job.get('error_message')}")
            service.shutdown(wait=False)
            return 1

    service.shutdown(wait=False)
    print(f"Done in {time.perf_counter() - overall_start:.2f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

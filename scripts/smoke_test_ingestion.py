"""
Manual smoke test for the ingestion pipeline.

Uses the Fake repositories (in-memory, no real database) and a real sample
file, so you can see the whole pipeline work before B1/B2's real
repository functions exist. Swap FakeDocumentRepository/FakeChunkRepository
for the real ones later — nothing else here changes.

Run from the backend/ directory:

    python -m scripts.smoke_test_ingestion /path/to/a/real/file.pdf
"""
import asyncio
import logging
import sys

from app.ai.ingestion import (
    DocumentForIngestion,
    FakeChunkRepository,
    FakeDocumentRepository,
    ingest_document,
)
from app.ai.ingestion.cleaning import clean_pages
from app.ai.ingestion.parsing import parse_document
from app.ai.llm.config import settings


async def main(file_path: str) -> None:
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")

    document_id = "doc-smoke-test-1"
    doc_repo = FakeDocumentRepository()
    doc_repo.add(
        DocumentForIngestion(
            document_id=document_id,
            org_id="org-smoke-test",
            course_id="course-smoke-test",
            file_path=file_path,
        )
    )
    chunk_repo = FakeChunkRepository()

    print(f"Provider:        {settings.llm_provider}")
    print(f"Embedding model: {settings.embedding_model}")
    print(f"File:            {file_path}")
    print("-" * 50)

    # Show the cleaning step's effect directly, since "did PII get masked /
    # did the repeated header get stripped" isn't visible from the final
    # chunk count alone.
    raw_pages = parse_document(file_path)
    cleaned_pages = clean_pages(raw_pages)
    print(f"Parsed {len(raw_pages)} page(s).")
    print("First cleaned page preview:")
    print("  " + cleaned_pages[0].text[:300].replace("\n", "\n  "))
    print("-" * 50)

    result = await ingest_document(
        document_id,
        doc_repo=doc_repo,
        chunk_repo=chunk_repo,
        chunk_tokens=settings.chunk_tokens,
        chunk_overlap=settings.chunk_overlap,
    )

    print(f"Status:      {result.status}")
    print(f"Chunk count: {result.chunk_count}")
    if result.error_message:
        print(f"Error:       {result.error_message}")

    assert result.status.value == "ready", "Ingestion did not complete successfully"
    assert result.chunk_count > 0, "No chunks were produced"

    stored = chunk_repo.chunks_by_document[document_id]
    print("-" * 50)
    print(f"Stored {len(stored)} chunk(s) in the fake repository:")
    for chunk in stored:
        preview = chunk.text[:80].replace("\n", " ")
        print(
            f"  [{chunk.chunk_index}] page={chunk.page_number} "
            f"tokens={chunk.token_count} dims={len(chunk.embedding)} "
            f"text={preview!r}..."
        )

    print("-" * 50)
    print("All ingestion smoke tests passed.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python -m scripts.smoke_test_ingestion <file_path>")
        sys.exit(1)
    asyncio.run(main(sys.argv[1]))

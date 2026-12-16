"""
Manual smoke test for retrieval. Ingests a real file (with the real embed()),
then runs the same question through all three search modes.

Run from backend/ with Ollama running:

    python -m scripts.smoke_test_retrieval sample_uploads/sample_course_material.pdf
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
from app.ai.llm.config import settings
from app.ai.retrieval import FakeChunkSearchRepository, SearchMode, retrieve

# QUESTIONS = [
#     "How do plants take in carbon dioxide?",
#     "What does the Calvin cycle do?",
# ]

QUESTIONS = [
    # "How do plants take in carbon dioxide?",
    # "What does the Calvin cycle do?",
    # "Where in the plant cell does photosynthesis occur?",
    # "What role does chlorophyll play in photosynthesis?",
    # "What are the two main stages of photosynthesis called?",
    # "What happens during the light-dependent reactions?",
    # "What products are formed during the light-dependent reactions?",
    # "How do plants absorb light energy from the sun?",
    # "What is the role of water in photosynthesis?",
    # "What gas do plants release as a byproduct of photosynthesis?",
    # "What is the overall chemical equation for photosynthesis?",
    # "How does the structure of a leaf support photosynthesis?",
    # "What are stomata and what function do they serve?",
    # "Why do plants appear green?",
    # "How does photosynthesis differ between C3 and C4 plants?",
    # "What factors can limit the rate of photosynthesis?",
    # "How does temperature affect the rate of photosynthesis?",
    # "What is the relationship between photosynthesis and cellular respiration?",
    "How do thylakoids contribute to the light reactions?",
    "Why is photosynthesis important for life on Earth?",
]


async def main(file_path: str) -> None:
    logging.basicConfig(level=logging.WARNING)

    org_id, course_id, document_id = "org-smoke", "course-smoke", "doc-smoke"

    # 1. Ingest with the real pipeline, using small chunks so there's something to rank.
    doc_repo = FakeDocumentRepository()
    doc_repo.add(DocumentForIngestion(
        document_id=document_id, org_id=org_id, course_id=course_id, file_path=file_path,
    ))
    ingest_repo = FakeChunkRepository()
    result = await ingest_document(
        document_id, doc_repo=doc_repo, chunk_repo=ingest_repo,
        chunk_tokens=120, chunk_overlap=20,
    )
    print(f"Ingestion: {result.status}, {result.chunk_count} chunks")
    assert result.status.value == "ready", result.error_message

    # 2. Load those chunks into the search side.
    search_repo = FakeChunkSearchRepository()
    search_repo.load(ingest_repo.chunks_by_document[document_id], org_id=org_id, course_id=course_id)

    # 3. Ask each question in every mode.
    for question in QUESTIONS:
        print("=" * 60)
        print(f"Q: {question}")
        for mode in SearchMode:
            hits = await retrieve(
                question, org_id=org_id, course_id=course_id,
                repo=search_repo, mode=mode,
            )
            print(f"  [{mode.value}]")
            for h in hits:
                preview = h.text[:70].replace("\n", " ")
                print(f"    score={h.score:.4f} page={h.page_number} :: {preview!r}")

    # 4. Isolation check: another organisation must see nothing.
    other = await retrieve(
        QUESTIONS[0], org_id="org-someone-else", course_id=course_id, repo=search_repo,
    )
    print("=" * 60)
    print(f"Isolation check (other org): {len(other)} results (must be 0)")
    assert len(other) == 0, "ISOLATION BREACH: another org can see these chunks"

    print("All retrieval smoke tests passed.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python -m scripts.smoke_test_retrieval <file_path>")
        sys.exit(1)
    asyncio.run(main(sys.argv[1]))

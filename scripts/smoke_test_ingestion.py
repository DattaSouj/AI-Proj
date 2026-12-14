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


async def main(file_path: str) -> None: # 2. // here file_path is the name of the document which is passed through
    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    # 3. // For logging on the terminal

    document_id = "doc-smoke-test-1" # 4. // the document_id because we're not connected to a db rn.
    doc_repo = FakeDocumentRepository() # 5. // Let's go to repository.py, and check out this class
    doc_repo.add( #6 we add it, now let's go to repository.py #8.
        DocumentForIngestion(
            document_id=document_id,
            org_id="org-smoke-test",
            course_id="course-smoke-test",
            file_path=file_path,
        )
    )
    chunk_repo = FakeChunkRepository() #7// let's look into this class in repository.py, go to #11 in 
    #// repository.py

    print(f"Provider:        {settings.llm_provider}") #8 // goes to ai/llm/config.py, and fetches the llm_provider from the .env
    print(f"Embedding model: {settings.embedding_model}")# // same as above
    print(f"File:            {file_path}") # // The file path which was given
    print("-" * 50)

    # Show the cleaning step's effect directly, since "did PII get masked /
    # did the repeated header get stripped" isn't visible from the final
    # chunk count alone.
    raw_pages = parse_document(file_path) #9 // Let's see how this function works: goto #1 in parsing.py, basically, after this function, raw_pages holds the raw pages, and
    # their page numbers
    cleaned_pages = clean_pages(raw_pages) #10 //We pass in the raw pages and their numbers to clean_pages,  Let's go to cleaning.py, comment #1
    print(f"Parsed {len(raw_pages)} page(s).")#11 // Here, after cleaning the input, we print out how just how many we cleaned
    print("First cleaned page preview:")
    print("  " + cleaned_pages[0].text[:300].replace("\n", "\n  "))
    print("-" * 50)#12// We give the preview of the first page above

    result = await ingest_document( #13// let's go to pipeline.py and go to #1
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
    asyncio.run(main(sys.argv[1])) # 1. // the argv[1] is the name of the document which is passed through

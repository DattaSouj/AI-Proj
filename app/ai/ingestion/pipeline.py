from __future__ import annotations

from app.ai.llm import embed

from .chunking import chunk_pages
from .cleaning import clean_pages
from .parsing import ParsingError, parse_document
from .repository import ChunkRepository, DocumentRepository
from .types import DocumentStatus, EmbeddedChunk, IngestResult

_EMBED_BATCH_SIZE = 64


async def ingest_document( #1 // this is the ingest_document function
    document_id: str,
    *,
    doc_repo: DocumentRepository,
    chunk_repo: ChunkRepository,
    chunk_tokens: int,
    chunk_overlap: int,
) -> IngestResult:
    """
    #2//   The entry point the Worker calls for an ingest job (matches the guide's
    interface table: Ingest(document_id) -> chunk_count | error). // page 10 of the 10 page pdf

    chunk_tokens / chunk_overlap are passed in explicitly (from
    app.ai.llm.config.settings, normally) rather than imported directly
    here, so this function stays easy to unit-test with different values
    without touching global settings.
    """
    await doc_repo.set_document_status(document_id, DocumentStatus.PROCESSING) #3// we change the this document's status to processing

    try:
        document = await doc_repo.get_document_for_ingestion(document_id) #4// we try to get the document for ingestion from doc_repo object passed in, see #15 in repository.py

        pages = parse_document(document.file_path) #5// like we did in the smoke test, we parse the document
        cleaned = clean_pages(pages)#6// likewise we clean the document
        chunks = chunk_pages( #7// Now we chunk the pages, goto #1 in chuncking.py, after this, we have Chunks ready to be embedded
            document_id,
            cleaned,
            chunk_tokens=chunk_tokens,
            chunk_overlap=chunk_overlap,
        )

        if not chunks: #8 // If chunking failed, raise error
            raise ParsingError("Parsing succeeded but produced no chunks (empty document).")

        embedded = await _embed_chunks(chunks, caller="ingestion", org_id=document.org_id) #9 // now we embed the chunks, using the function defined below, we 
        """
        #11. we have named the caller ingestion as is outlined in the ai pdf.
        """

        await chunk_repo.delete_chunks_for_document(document_id) #12// We delete the chunks before inserting it, because we don't want duplicates, tell 
        # whoever is implementing this function to take care of this case
        await chunk_repo.insert_chunks(embedded) #13 we then  insert the chunks, also tell whoever is doing this

        await doc_repo.set_document_status(document_id, DocumentStatus.READY) #14 // Now we set the document status to READY
        return IngestResult(
            document_id=document_id,
            status=DocumentStatus.READY,
            chunk_count=len(embedded),
        )

    except ParsingError as exc:
        # Not retried: the file itself is the problem, not a transient one.
        message = str(exc)
        await doc_repo.set_document_status(
            document_id, DocumentStatus.FAILED, error_message=message
        )
        return IngestResult(document_id=document_id, status=DocumentStatus.FAILED, error_message=message)

    except Exception as exc:
        # Anything else (e.g. embed() exhausted its own retries and still
        # failed) — fail cleanly rather than leaving the document stuck on
        # "processing" forever.
        message = f"Ingestion failed: {exc}"
        await doc_repo.set_document_status(
            document_id, DocumentStatus.FAILED, error_message=message
        )
        return IngestResult(document_id=document_id, status=DocumentStatus.FAILED, error_message=message)


async def _embed_chunks(chunks, *, caller: str, org_id: str) -> list[EmbeddedChunk]: #10// we pass in the chunks, along with the caller, and the org_id
    embedded: list[EmbeddedChunk] = []                                                # // We have an empty list to start with
    for batch_start in range(0, len(chunks), _EMBED_BATCH_SIZE):                      # // Then we start to embed
        batch = chunks[batch_start : batch_start + _EMBED_BATCH_SIZE]
        result = await embed([c.text for c in batch], caller=caller, org_id=org_id)   # we call the embed function in the llm_adapter
        for chunk, vector in zip(batch, result.vectors):
            embedded.append(EmbeddedChunk(**chunk.model_dump(), embedding=vector))    # We then append the EmbeddedChunk(see from types, it is just a list of floats) to embedded
    return embedded                                                                   # we then return the list of floats, let's go back to #11

from __future__ import annotations

from enum import Enum # // built in tool in python for defining a fixed, names set of choices

from pydantic import BaseModel


class DocumentStatus(str, Enum): #1.  // inheriting from both `str` and `Enum` is a specific, deliberate 
# // pattern: it means `DocumentStatus.READY` behaves like an enum and string at the same time.
    """Matches the status field the guide describes: processing -> ready/failed."""

    PROCESSING = "processing"
    READY = "ready"
    FAILED = "failed"


class RawPage(BaseModel): #2 // Holds the page number and the text, straight out of the file
    """One page of extracted text, straight out of the parser — not cleaned yet."""

    page_number: int
    text: str


class Chunk(BaseModel):
    """
    One chunk, ready to be embedded and stored. This does NOT include the
    embedding vector itself — that's attached separately once llm.embed()
    has run, so this type stays usable before and after embedding.
    """

    document_id: str
    page_number: int
    text: str
    token_count: int
    chunk_index: int  # position within the document, for stable ordering


class EmbeddedChunk(Chunk):
    """A Chunk plus its embedding vector — what actually gets inserted."""

    embedding: list[float]


class IngestResult(BaseModel):
    document_id: str
    status: DocumentStatus
    chunk_count: int = 0
    error_message: str | None = None

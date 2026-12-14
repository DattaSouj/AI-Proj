from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from .types import DocumentStatus, EmbeddedChunk


@dataclass
class DocumentForIngestion:
    """What the pipeline needs to know about a document to ingest it.
    The real version of this will come from B1/B2's repository layer —
    this is just the shape we're asking them for.

    The ingestion pipeline only needs these four pieces of information to process a document.

    doc = DocumentForIngestion(
    document_id="123",
    org_id="ecolab",
    course_id="course42",
    file_path="/docs/file.pdf"
    ) 
    
    """

    document_id: str
    org_id: str
    course_id: str
    file_path: str


class DocumentRepository(Protocol): #14 // Protocol is just like abc, but, we don't need to inherit any
# // thing, all we need that the functions below are defined
    """
    The contract we need from the backend for documents. AI1 never writes
    SQL directly — whoever implements this (B1/B2, most likely) owns the
    actual database access; we only call these two methods.
    """

    async def get_document_for_ingestion(self, document_id: str) -> DocumentForIngestion: #15// this gives us the document if we pass in its id
        ...

    async def set_document_status(
        self, document_id: str, status: DocumentStatus, *, error_message: str | None = None
    ) -> None:
        ...


class ChunkRepository(Protocol):
    """The contract we need from the backend for chunk storage."""

    async def delete_chunks_for_document(self, document_id: str) -> None:
        """Called before inserting new chunks, so re-running ingestion on
        the same document never creates duplicates (see the guide's
        acceptance criterion on idempotent re-ingestion)."""
        ...

    async def insert_chunks(self, chunks: list[EmbeddedChunk]) -> None:
        ...


# --- Fake implementations, for local testing only -------------------------
# These are NOT for production use. They exist so the pipeline can be run
# and smoke-tested before B1/B2's real repository functions exist. Delete
# or move these to a tests/ folder once the real ones are wired in.


@dataclass
class FakeDocumentRepository: #1. // coming from smoke_test_ingestion.py

    # 2.// These are all just instance variables, which will be assigned later
    documents: dict[str, DocumentForIngestion] = field(default_factory=dict) # 3. // See below
    # 4. // it is basically a mapping, a string is mapped to DocumentForIngestion enum 
    # // that enum is basically a data structure which holds the things mentioned above
    statuses: dict[str, DocumentStatus] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)


    #7 //. see, the thing is we're not connected to a db right now, so we're adding an id
    #// manually instead of from the db. let's now go to smoke_test_ingestion #6.
    def add(self, doc: DocumentForIngestion) -> None: # 5. // So, like in smoke_test_ingestion.py #5,
    #// we would create an object of this class, and call this method on it with the document passed in
    #// , to create a document for ingestion
        self.documents[doc.document_id] = doc
    # 6.// ok, so self == this, on the self object, we see the documents variable
    #// since that variable is mapping or a dictionary, and we pass in that doc's document id, and 
    #// map it to the doc itself.

    async def get_document_for_ingestion(self, document_id: str) -> DocumentForIngestion:
    #8// coming from smoke_test_ingestin #6: now, this function gets the document for ingestion
    #// from the ai_jobs queue, not our work
    #// to do, done by Backend, they must have this function, otherwise, we won't be able to
    #// get the document.
        return self.documents[document_id]
    #9// we have already set the documents dictionary, so now we can just return the document from the 
    #// document id
    # but Backend 1/2 will actually have to call it from the database, which is why we have set it as
    # async

    #10. //  This is also done by backend, where they poll the status of the document
    # from the document id, and set the status
    # we call it from `this` object, pass in document id, its status which we want to give
    # or optionally an error message
    # all handled by the backend
    # look types.py #1 for more info
    # let's now go to 
    async def set_document_status(
        self, document_id: str, status: DocumentStatus, *, error_message: str | None = None
    ) -> None:
        self.statuses[document_id] = status
        if error_message:
            self.errors[document_id] = error_message


@dataclass
class FakeChunkRepository: #// 11. Okay, again we do the same thing here, this time chunks by document is a map from string to a list of embedded chunks of text
#// whose default value is {}, an empty dictionary.
#// This is also a duck typed class -> read up on what is duck typing for the backend person.
#// We can read up on this or go directly to smoke_test_ingestion #8
    chunks_by_document: dict[str, list[EmbeddedChunk]] = field(default_factory=dict)

    async def delete_chunks_for_document(self, document_id: str) -> None: #// 12. an async function for deleting chunks related to the given document id
        self.chunks_by_document.pop(document_id, None) #// we pop the chunk mapped to the particular document id

    async def insert_chunks(self, chunks: list[EmbeddedChunk]) -> None: #13// we insert the chunks by calling it on the object, and giving it a list for that object.
        for chunk in chunks: #// each chunk in chunks are appended in the dictionary above, through its mapped id, to the chunk where it is mapped to.
            self.chunks_by_document.setdefault(chunk.document_id, []).append(chunk)


"""
documents = {
"123": DocumentForIngestion(...)
}

statuses = {
"123": DocumentStatus.COMPLETED
}

errors = {
"456": "PDF parsing failed"
}
"""

# from 3.// if document just takes in a dict, why not just give an empty dictionary as the default like
# documents: dict = {}
# this would be wrong, as its a bug or a glitch, because, that is mutable
# and mutable instances can be shared between objects.
# so doing this, forces it to make new dictionaries for each object that is made from this class.
# but it is essentially the same as writing dict = {}
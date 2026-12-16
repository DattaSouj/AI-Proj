from __future__ import annotations

from enum import Enum

from pydantic import BaseModel


class SearchMode(str, Enum):
    """The three modes the guide requires: hybrid is the default for the tutor."""

    HYBRID = "hybrid"
    DENSE = "dense"      # semantic only (embedding similarity)
    KEYWORD = "keyword"  # exact-ish word matching only


class RetrievedChunk(BaseModel):
    """One search result: enough to show a citation (document + page) and text to answer from."""

    chunk_id: int
    document_id: str
    page_number: int
    text: str
    score: float

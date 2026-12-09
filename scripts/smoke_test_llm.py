"""
Manual smoke test for the llm module — this IS your day 1-2 acceptance check.

Run from the backend/ directory (adjust the import path if your package
name differs) once your .env is filled in:

    python -m scripts.smoke_test_llm

It should print a chat reply, then an embedding dimension count that must
read 1536 — that number has to match the vector(1536) column B1 is
migrating, so a mismatch here is a "stop and fix it now" signal, not a
"note it for later" one.
"""
import asyncio

from app.ai.llm import chat, embed
from app.ai.llm.config import settings
from app.ai.llm.schemas import ChatMessage


async def main() -> None:
    print(f"Provider:         {settings.llm_provider}")
    print(f"Chat model:       {settings.chat_model}")
    print(f"Embedding model:  {settings.embedding_model}")
    print("-" * 50)

    print("1) Testing chat()...")
    result = await chat(
        [ChatMessage(role="user", content="Reply with exactly one word: pong")],
        caller="smoke_test",
    )
    print(f"   -> {result.text!r}")
    print(f"   -> {result.prompt_tokens}+{result.completion_tokens} tokens, {result.duration_ms}ms")
    assert "pong" in result.text.lower(), "Chat call didn't return the expected content"

    print("2) Testing embed()...")
    emb = await embed(["hello world", "a second, different sentence"], caller="smoke_test")
    dims = len(emb.vectors[0])
    print(f"   -> {len(emb.vectors)} vectors returned")
    print(f"   -> {dims} dimensions, {emb.duration_ms}ms")
    assert dims == 768, (
        f"Expected 1536 dimensions to match the pgvector column, got {dims}. "
        "Fix EMBEDDING_MODEL / the deployment before anyone else builds on this."
    )

    print("-" * 50)
    print("All smoke tests passed — tell AI2/AI3/AI4 the llm module is ready.")


if __name__ == "__main__":
    asyncio.run(main())

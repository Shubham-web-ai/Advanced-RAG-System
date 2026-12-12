"""HyDE (Hypothetical Document Embeddings) passage generation."""

from __future__ import annotations

from typing import Any

from retrieval.query_rewriting import invoke_llm_text


def generate_hypothetical_document(llm: Any, question: str) -> str:
    """Generate a short hypothetical reference passage for vector retrieval."""
    prompt = f"""
Write a short hypothetical passage that would directly answer
the user's question if it appeared in a reference document.
Use relevant technical terms. Do not mention that it is hypothetical.
Do not add a heading.

Question: {question}
"""
    return invoke_llm_text(llm, prompt)

"""Step-Back Prompting query generation."""

from __future__ import annotations

from typing import Any

from retrieval.query_rewriting import invoke_llm_text


def generate_step_back_query(llm: Any, question: str) -> str:
    """Rewrite a specific question into a broader, foundational concept query."""
    prompt = f"""
You are helping retrieve information from a knowledge document.
Rewrite the question as one broader, foundational question.
Focus on the underlying concept or principle needed to answer it.
Do not answer the question. Return only the broader question.

Original question: {question}
"""
    result = invoke_llm_text(llm, prompt)
    return result.splitlines()[0].strip() if result else question

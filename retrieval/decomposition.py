"""Query Decomposition into independent sub-questions."""

from __future__ import annotations

from typing import Any, List

from retrieval.query_rewriting import clean_query_lines, invoke_llm_text


def generate_sub_questions(llm: Any, question: str, limit: int = 4) -> List[str]:
    """Decompose a multi-part question into focused, independent sub-questions."""
    prompt = f"""
Break the user's question into 3 or 4 focused sub-questions.
Each must be independently understandable and cover a different
part of the original question. Return only one question per line.

Original question: {question}
"""
    questions = clean_query_lines(invoke_llm_text(llm, prompt), limit=limit)
    return questions or [question]

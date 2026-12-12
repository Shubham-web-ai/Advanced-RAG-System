"""Multi-Query Retrieval query generation."""

from __future__ import annotations

from typing import Any, List

from retrieval.query_rewriting import clean_query_lines, invoke_llm_text


def generate_multi_queries(llm: Any, question: str, limit: int = 3) -> List[str]:
    """Generate alternative phrasings of the user's question for broader recall."""
    prompt = f"""
Generate three alternative search queries for the user's question.
Use different wording and preserve the original meaning.
Return only one query per line. No numbering or explanation.

Question: {question}
"""
    queries = clean_query_lines(invoke_llm_text(llm, prompt), limit=limit)
    return queries or [question]

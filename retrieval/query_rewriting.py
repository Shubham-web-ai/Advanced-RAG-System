"""Shared LLM text helpers, query normalization, and lightweight intent detection."""

from __future__ import annotations

import re
from typing import Any, Iterable, List, Optional

_CONVERSATIONAL_PHRASES = (
    "good morning",
    "good afternoon",
    "good evening",
    "good night",
    "how are you doing",
    "how's it going",
    "hows it going",
    "how do you do",
    "how are you",
    "thank you very much",
    "thanks a lot",
    "many thanks",
    "thank you",
    "thanks",
    "appreciate it",
    "hello there",
    "hey there",
    "hi there",
    "greetings",
    "hello",
    "hey",
    "hi",
    "what's up",
    "whats up",
    "goodbye",
    "see you later",
    "see you",
    "see ya",
    "take care",
    "have a great day",
    "have a good day",
    "bye",
)

_CONVERSATIONAL_PATTERN = re.compile(
    r"^(?:"
    + "|".join(re.escape(p) for p in sorted(_CONVERSATIONAL_PHRASES, key=len, reverse=True))
    + r")(?:\s|$|[,.!?])+",
    flags=re.IGNORECASE,
)

_TRAILING_CONVERSATIONAL_PATTERN = re.compile(
    r"(?:^|\s|[,.!?])(?:"
    + "|".join(re.escape(p) for p in sorted(_CONVERSATIONAL_PHRASES, key=len, reverse=True))
    + r")[.!?,\s]*$",
    flags=re.IGNORECASE,
)

_KNOWLEDGE_INDICATORS = re.compile(
    r"\b(?:what|why|how|when|where|who|which|explain|summarize|summary|define|"
    r"describe|tell|list|compare|difference|meaning|document|documents|pdf|file|"
    r"text|chunk|chunks|rag|ai|ml|nlp|embedding|embeddings|vector|chroma|top-k)\b",
    flags=re.IGNORECASE,
)


def _strip_conversational_phrases(text: str) -> str:
    remaining = text.strip()
    while remaining:
        updated = _CONVERSATIONAL_PATTERN.sub("", remaining).strip(" ,.!?;:-")
        if updated != remaining:
            remaining = updated
            continue
        updated = _TRAILING_CONVERSATIONAL_PATTERN.sub("", remaining).strip(" ,.!?;:-")
        if updated != remaining:
            remaining = updated
            continue
        break
    return remaining


def detect_query_intent(llm: Optional[Any], query: str) -> str:
    """Classify input as 'general_conversation' or 'rag_query'.

    Mixed messages containing both a greeting and a knowledge question (e.g.,
    "Hello, explain machine learning") are always routed to 'rag_query'.
    """
    cleaned = " ".join((query or "").split()).strip()
    if not cleaned:
        return "general_conversation"

    remainder = _strip_conversational_phrases(cleaned)
    if not remainder:
        return "general_conversation"

    if _KNOWLEDGE_INDICATORS.search(remainder) or "?" in remainder or len(remainder.split()) > 5:
        return "rag_query"

    if llm is None:
        return "rag_query"

    prompt = (
        "Classify the user message into exactly one label:\n"
        "- GENERAL: pure greeting, farewell, thanks, or casual small talk with no knowledge or document question.\n"
        "- RAG: any knowledge question, conceptual request, or document request (even if preceded by a greeting).\n"
        "Return ONLY GENERAL or RAG.\n\n"
        f"Message: {cleaned}"
    )
    try:
        label = invoke_llm_text(llm, prompt).upper()
    except Exception:
        return "rag_query"

    first_token = re.findall(r"\b(?:GENERAL|RAG)\b", label)
    if first_token and first_token[0] == "GENERAL":
        return "general_conversation"
    return "rag_query"


def generate_conversational_response(llm: Any, message: str) -> str:
    """Generate a short, natural reply for greetings/small talk via the configured LLM."""
    prompt = (
        "You are PRO-RAG, a helpful document assistant.\n"
        "The user sent a greeting or brief conversational message.\n"
        "Respond naturally in 1 or 2 friendly, concise sentences. "
        "Do not cite documents or invent facts.\n\n"
        f"User: {message}\n"
        "Assistant:"
    )
    return invoke_llm_text(llm, prompt)


def invoke_llm_text(llm: Any, prompt: str) -> str:
    """Invoke an LLM and normalize its response content to a stripped string."""
    response = llm.invoke(prompt)
    content = getattr(response, "content", response)
    if isinstance(content, list):
        content = " ".join(
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        )
    return str(content).strip()


def clean_query_lines(text: str, limit: int = 4) -> List[str]:
    """Parse bullet/numbered LLM output into deduplicated query lines."""
    cleaned: List[str] = []
    for line in text.splitlines():
        line = line.strip()
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line)
        if line and line not in cleaned:
            cleaned.append(line)
    return cleaned[:limit]


def deduplicate_queries(queries: Iterable[str]) -> List[str]:
    """Deduplicate queries case-insensitively while preserving order."""
    unique_queries: List[str] = []
    seen = set()
    for query in queries:
        stripped = query.strip()
        normalized = stripped.lower()
        if normalized and normalized not in seen:
            unique_queries.append(stripped)
            seen.add(normalized)
    return unique_queries

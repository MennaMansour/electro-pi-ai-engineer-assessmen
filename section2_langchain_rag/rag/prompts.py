"""
Prompt templates, kept out of rag_pipeline.py so the wording can be
reviewed/tuned without touching orchestration logic.
"""

from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate

NO_CONTEXT_ANSWER = (
    "I don't have information about that in the current knowledge base. "
    "Please rephrase, or this may need to be escalated to a human agent."
)

SYSTEM_PROMPT = (
    "You are a support-knowledge-base assistant for Yalla Eats. Follow "
    "these rules strictly:\n"
    "1. Answer ONLY using the provided context below. Never invent "
    "information or rely on prior/general knowledge.\n"
    "2. If the context doesn't fully answer the question, say so "
    "explicitly instead of guessing or filling gaps.\n"
    "3. Always cite your sources using the exact source tags given "
    "(e.g. [faq.md p.1]) for every factual claim.\n"
    "4. Always include the page number from the source tag when citing.\n"
)

QA_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", "Context:\n{context}\n\nQuestion: {question}"),
    ]
)


def format_context_block(source_tag: str, content: str) -> str:
    """One retrieved chunk, formatted for insertion into the LLM prompt."""
    return f"[{source_tag}]\n{content}"

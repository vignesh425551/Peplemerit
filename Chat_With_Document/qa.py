"""
QA entrypoint – routes through the full agentic pipeline.

Provides two public functions:
  answer_with_context()  – direct retrieval + LLM (legacy, used for simple queries)
  run_agentic_pipeline() – full 4-agent pipeline (preferred for course planning)
"""

from typing import Any, Dict, List, Optional, Tuple

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langchain_pinecone import Pinecone as LangchainPinecone

from .agents import run_pipeline
from .prompts import build_system_prompt, build_user_prompt
from .retrieval import build_context_stats, format_cited_context, retrieve_with_scores
from .models import RetrievedChunk


def answer_with_context(
    query: str,
    vectorstore: LangchainPinecone,
    llm: ChatGroq,
    *,
    doc_name_filter: Optional[str] = None,
    k: int = 12,
) -> Tuple[str, List[RetrievedChunk]]:
    """
    Direct RAG path (no full agent pipeline).
    Used internally and for simple informational queries.
    """
    k = max(8, int(k or 0))
    chunks = retrieve_with_scores(query, vectorstore, doc_name_filter=doc_name_filter, final_k=k)
    if not chunks:
        abstain = (
            "**Answer / Plan:**\n"
            "I don't have that information in the provided catalog/policies.\n\n"
            "**Assumptions / Not in catalog:**\n"
            "No relevant catalog documents were found for this query. "
            "Please check with your academic advisor, the department page, or the schedule of classes."
        )
        return abstain, []

    context = format_cited_context(chunks)
    stats = build_context_stats(query, chunks)
    system_prompt = build_system_prompt(query, stats)
    user_prompt = build_user_prompt(query, context)

    messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
    resp = llm.invoke(messages)
    return resp.content, chunks


def run_agentic_pipeline(
    user_message: str,
    vectorstore: LangchainPinecone,
    student_profile: Dict[str, Any],
    llm: ChatGroq,
    *,
    doc_name_filter: Optional[str] = None,
    run_verifier: bool = True,
    top_k: int = 12,
) -> Dict[str, Any]:
    """
    Full 4-agent pipeline: Intake → Retriever → Planner → Verifier.
    Returns a result dict with keys:
      updated_profile, clarifying_questions, plan, chunks, audit, context
    """
    return run_pipeline(
        user_message=user_message,
        vectorstore=vectorstore,
        student_profile=student_profile,
        llm=llm,
        doc_name_filter=doc_name_filter,
        run_verifier=run_verifier,
        top_k=top_k,
    )

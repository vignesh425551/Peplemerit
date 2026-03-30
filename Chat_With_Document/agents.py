"""
Agentic pipeline for the Prerequisite & Course Planning Assistant.

Three LangChain-based "agents" (implemented as structured chains/tools):
  1. IntakeAgent         – collect & normalize student profile; emit clarifying questions
  2. CatalogRetrieverAgent – retrieve relevant catalog chunks via Pinecone RAG
  3. PlannerAgent        – generate a cited course plan / eligibility answer
  4. VerifierAgent       – audit the plan for missing citations / unsupported claims

Each agent is a callable that accepts a dict and returns a dict, making them
easy to chain together or invoke independently.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langchain_pinecone import Pinecone as LangchainPinecone

from .models import RetrievedChunk
from .retrieval import build_context_stats, format_cited_context, retrieve_with_scores


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

REQUIRED_STUDENT_FIELDS = ["completed_courses", "target_program"]
OPTIONAL_STUDENT_FIELDS = ["grades", "target_term", "max_credits", "transfer_credits", "catalog_year"]


def _missing_fields(profile: Dict[str, Any]) -> List[str]:
    """Return list of required fields not yet provided."""
    missing = []
    for f in REQUIRED_STUDENT_FIELDS:
        val = profile.get(f)
        if not val or (isinstance(val, (list, str)) and len(val) == 0):
            missing.append(f)
    return missing


# ---------------------------------------------------------------------------
# 1. IntakeAgent
# ---------------------------------------------------------------------------

INTAKE_SYSTEM = """You are an academic advising intake assistant.
Your job is to:
1. Parse the student's message and extract any relevant profile information:
   - completed_courses: list of course codes already completed (e.g., CS101, MATH120)
   - grades: dict mapping course code to grade (e.g., {"CS101": "B+", "MATH120": "A"})
   - target_program: the degree/major they are pursuing
   - target_term: the upcoming term (e.g., "Fall 2025", "Spring 2026")
   - max_credits: maximum credit hours for the next term (integer)
   - transfer_credits: list of transfer courses
   - catalog_year: catalog year (e.g., "2024-2025")
2. Return a JSON object with exactly these keys (use null for missing info):
{
  "completed_courses": [...],
  "grades": {...},
  "target_program": "...",
  "target_term": "...",
  "max_credits": null,
  "transfer_credits": [...],
  "catalog_year": "...",
  "clarifying_questions": ["Q1?", "Q2?"]
}
- If target_program is missing, add a clarifying question.
- If completed_courses is missing, add a clarifying question.
- Output ONLY valid JSON, no extra text.
"""


def intake_agent(
    user_message: str,
    existing_profile: Optional[Dict[str, Any]] = None,
    llm: Optional[ChatGroq] = None,
) -> Dict[str, Any]:
    """
    Parse the student's message, merge with existing profile, and return updated profile.
    Also emits clarifying_questions if required fields are missing.
    """
    import json

    if llm is None:
        from .caching import get_llm
        llm = get_llm()

    base_profile = existing_profile or {}
    prompt = f"""Existing student profile (may be empty): {json.dumps(base_profile)}

Student message: {user_message}

Extract / update the profile. Return JSON only."""

    messages = [SystemMessage(content=INTAKE_SYSTEM), HumanMessage(content=prompt)]
    resp = llm.invoke(messages)
    raw = resp.content.strip()

    # Strip markdown code fences if present
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)

    try:
        parsed = json.loads(raw)
    except Exception:
        # Fall back: return existing profile with a generic clarifying question
        parsed = dict(base_profile)
        parsed["clarifying_questions"] = [
            "Could you tell me which courses you have already completed?",
            "What is your target degree program or major?",
        ]

    # Merge: existing profile takes lower priority than freshly parsed values
    merged = dict(base_profile)
    for k, v in parsed.items():
        if v is not None and v != [] and v != {}:
            merged[k] = v

    # Always recompute clarifying questions
    missing = _missing_fields(merged)
    cqs = parsed.get("clarifying_questions") or []
    if "completed_courses" in missing and not any("completed" in q.lower() or "course" in q.lower() for q in cqs):
        cqs.append("Which courses have you already completed? Please list the course codes (e.g., CS101, MATH120).")
    if "target_program" in missing and not any("program" in q.lower() or "major" in q.lower() or "degree" in q.lower() for q in cqs):
        cqs.append("What is your target degree program or major?")

    merged["clarifying_questions"] = cqs[:5]  # max 5 questions
    return merged


# ---------------------------------------------------------------------------
# 2. CatalogRetrieverAgent
# ---------------------------------------------------------------------------

def catalog_retriever_agent(
    query: str,
    vectorstore: LangchainPinecone,
    *,
    doc_name_filter: Optional[str] = None,
    top_k: int = 12,
) -> Tuple[str, List[RetrievedChunk]]:
    """
    Retrieve the most relevant catalog chunks for the query.
    Returns (formatted_context_string, list_of_RetrievedChunk).
    """
    chunks = retrieve_with_scores(
        query,
        vectorstore,
        doc_name_filter=doc_name_filter,
        final_k=top_k,
    )
    if not chunks:
        return "", []
    context = format_cited_context(chunks)
    return context, chunks


# ---------------------------------------------------------------------------
# 3. PlannerAgent
# ---------------------------------------------------------------------------

PLANNER_SYSTEM = """You are an academic course planning assistant grounded strictly in
catalog documents. You MUST follow this output format exactly:

---
**Answer / Plan:**
<Eligibility decision (Eligible / Not eligible / Need more info) OR proposed course list>

**Why (requirements / prereqs satisfied):**
<Step-by-step reasoning citing chunks. Show prerequisite chains explicitly.>

**Citations:**
<List each citation as: [chunk_N] Source: <filename or URL> | Section: <heading if known>>

**Clarifying Questions (if needed):**
<List up to 5 questions when information is incomplete. Say "None." if not needed.>

**Assumptions / Not in catalog:**
<List any assumption made. If a fact is not in the provided context, say so explicitly.
NEVER invent facts. For availability questions, state: "I don't have that information
in the provided catalog/policies. Please check with your advisor or the schedule of classes.">
---

Hard rules:
- Every claim about a prerequisite, requirement, or rule MUST cite at least one chunk [N].
- If a claim cannot be cited, do NOT state it as fact – put it under Assumptions.
- If the policy is genuinely not in the documents, say so and suggest next steps.
- Do NOT use external knowledge beyond the catalog chunks provided.
"""


def planner_agent(
    query: str,
    context: str,
    student_profile: Dict[str, Any],
    llm: Optional[ChatGroq] = None,
) -> str:
    """
    Generate a cited answer/plan from the retrieved catalog context.
    """
    import json

    if llm is None:
        from .caching import get_llm
        llm = get_llm()

    profile_summary = json.dumps(
        {k: v for k, v in student_profile.items() if k != "clarifying_questions"},
        indent=2,
    )

    user_prompt = f"""### Student Profile
{profile_summary}

### Student Question
{query}

### Retrieved Catalog Context
Use ONLY this context to answer. Treat it as ground truth.

{context}

Now produce the structured response following the required format exactly."""

    messages = [SystemMessage(content=PLANNER_SYSTEM), HumanMessage(content=user_prompt)]
    resp = llm.invoke(messages)
    return resp.content


# ---------------------------------------------------------------------------
# 4. VerifierAgent
# ---------------------------------------------------------------------------

VERIFIER_SYSTEM = """You are an academic advising auditor. You review a proposed plan/answer
for quality and accuracy.

Check for:
1. Every factual claim about a prerequisite, rule, or requirement has a [chunk_N] citation.
2. No invented facts (facts not traceable to any chunk).
3. "Not in catalog" items are properly flagged in the Assumptions section.
4. Prerequisite chains are correctly followed (A → B → C order).
5. If eligibility is stated, the evidence actually supports it.

Return a JSON audit report:
{
  "citation_coverage_ok": true/false,
  "unsupported_claims": ["claim1", ...],
  "prereq_chain_correct": true/false,
  "issues": ["issue1", ...],
  "verdict": "PASS" | "NEEDS_REVISION",
  "revised_assumptions": "text to append to Assumptions section if any corrections needed"
}
Output ONLY valid JSON."""


def verifier_agent(
    plan_text: str,
    context: str,
    llm: Optional[ChatGroq] = None,
) -> Dict[str, Any]:
    """
    Audit the planner's output for citation quality and correctness.
    Returns a dict with audit results.
    """
    import json

    if llm is None:
        from .caching import get_llm
        llm = get_llm()

    user_prompt = f"""### Plan / Answer to audit:
{plan_text}

### Available catalog context (ground truth):
{context[:4000]}

Audit the plan. Return JSON only."""

    messages = [SystemMessage(content=VERIFIER_SYSTEM), HumanMessage(content=user_prompt)]
    resp = llm.invoke(messages)
    raw = resp.content.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)

    try:
        return json.loads(raw)
    except Exception:
        return {
            "citation_coverage_ok": None,
            "unsupported_claims": [],
            "prereq_chain_correct": None,
            "issues": ["Verifier could not parse its own output."],
            "verdict": "UNKNOWN",
            "revised_assumptions": "",
        }


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

def run_pipeline(
    user_message: str,
    vectorstore: LangchainPinecone,
    student_profile: Dict[str, Any],
    llm: Optional[ChatGroq] = None,
    *,
    doc_name_filter: Optional[str] = None,
    run_verifier: bool = True,
    top_k: int = 12,
) -> Dict[str, Any]:
    """
    End-to-end pipeline:
      IntakeAgent → CatalogRetrieverAgent → PlannerAgent → VerifierAgent

    Returns a dict with:
      - updated_profile: merged student profile
      - clarifying_questions: list of questions (may be empty)
      - plan: the planner's structured answer
      - chunks: list of RetrievedChunk objects
      - audit: verifier report (or None)
      - context: raw cited context string
    """
    if llm is None:
        from .caching import get_llm
        llm = get_llm()

    # Step 1: Intake
    updated_profile = intake_agent(user_message, existing_profile=student_profile, llm=llm)
    cqs = updated_profile.get("clarifying_questions", [])

    # Step 2: Retrieve (even if profile incomplete – retrieve to answer what we can)
    # Build a retrieval query that combines user message + key profile facts
    profile_ctx = ""
    prog = updated_profile.get("target_program") or ""
    completed = updated_profile.get("completed_courses") or []
    if prog:
        profile_ctx += f" program:{prog}"
    if completed:
        profile_ctx += " " + " ".join(completed[:5])

    retrieval_query = user_message + profile_ctx
    context, chunks = catalog_retriever_agent(
        retrieval_query, vectorstore, doc_name_filter=doc_name_filter, top_k=top_k
    )

    # If no chunks found at all
    if not chunks:
        plan = (
            "**Answer / Plan:**\nI don't have that information in the provided catalog/policies.\n\n"
            "**Citations:**\nNone – no relevant catalog chunks were retrieved.\n\n"
            "**Assumptions / Not in catalog:**\n"
            "The catalog documents currently indexed do not contain information relevant to this query. "
            "Please check with your academic advisor, department page, or schedule of classes.\n"
        )
        return {
            "updated_profile": updated_profile,
            "clarifying_questions": cqs,
            "plan": plan,
            "chunks": [],
            "audit": None,
            "context": "",
        }

    # Step 3: Plan
    plan = planner_agent(user_message, context, updated_profile, llm=llm)

    # Step 4: Verify
    audit = None
    if run_verifier:
        audit = verifier_agent(plan, context, llm=llm)
        # If verifier found issues, append revised_assumptions note
        if audit.get("verdict") == "NEEDS_REVISION" and audit.get("revised_assumptions"):
            plan += f"\n\n> ⚠️ **Audit Note:** {audit['revised_assumptions']}"

    return {
        "updated_profile": updated_profile,
        "clarifying_questions": cqs,
        "plan": plan,
        "chunks": chunks,
        "audit": audit,
        "context": context,
    }

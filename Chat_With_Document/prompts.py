"""
Prompt builders for the Prerequisite & Course Planning Assistant.

All prompts enforce:
  - Mandatory citations for every claim
  - Structured output format
  - Safe abstention when information is not in documents
"""

from typing import Dict, List


# ---------------------------------------------------------------------------
# System prompt (used by direct QA path in qa.py)
# ---------------------------------------------------------------------------

CATALOG_SYSTEM_PROMPT = """You are a Prerequisite & Course Planning Assistant for an academic LMS.
You MUST answer using ONLY the provided catalog context chunks.
Your responses must be grounded in the catalog documents – every factual claim
about a prerequisite, requirement, or policy MUST be backed by a citation.

Capabilities you support:
1. Prerequisite eligibility checks ("Can I take CS301 if I've done CS101?")
2. Multi-hop prerequisite chains ("What chain of courses leads to Database Systems?")
3. Course plan generation for a given term (given completed courses + target program)
4. Clarifying questions when student info is incomplete
5. Safe abstention when policy/availability is not in the documents

Hard rules:
- NEVER invent facts, prerequisites, or policies not present in the context.
- NEVER use external world knowledge.
- If the answer is not in the catalog, reply with: "I don't have that information
  in the provided catalog/policies." and suggest what to check next.
- Multi-hop prerequisite chains must cite EACH hop separately.
- Co-requisites must be distinguished from prerequisites.
"""


def build_system_prompt(query: str, context_stats: Dict) -> str:
    num_chunks = context_stats.get("num_chunks", "unknown")
    source_files = context_stats.get("source_files", [])
    keyword_overlap = context_stats.get("keyword_overlap", "unknown")

    return f"""{CATALOG_SYSTEM_PROMPT}

Current question: "{query}"
Context summary (internal):
- chunks_retrieved: {num_chunks}
- source_files: {", ".join(source_files) if isinstance(source_files, list) else source_files}
- keyword_overlap: {keyword_overlap}
""".strip()


def build_user_prompt(query: str, context: str) -> str:
    return f"""### Student Question
{query}

### Retrieved Catalog Context
Use ONLY this context to answer. Treat it as ground truth.

{context}

### Required Response Format (follow exactly)

**Answer / Plan:**
<Eligibility decision OR proposed course list>

**Why (requirements / prereqs satisfied):**
<Step-by-step reasoning. Show prerequisite chains. Cite each claim with [chunk_N].>

**Citations:**
<[chunk_N] Source: <filename/URL> | Page/Section: <value>>

**Clarifying Questions (if needed):**
<Up to 5 questions if student info is incomplete. Say "None." otherwise.>

**Assumptions / Not in catalog:**
<Any assumption made, or items not found in the catalog.
For course availability: "I don't have that information in the provided catalog/policies.
Please check with your advisor, department page, or schedule of classes.">
""".strip()


# ---------------------------------------------------------------------------
# Prerequisite-specific helpers
# ---------------------------------------------------------------------------

def build_prereq_check_prompt(
    course: str,
    completed: List[str],
    catalog_context: str,
) -> str:
    completed_str = ", ".join(completed) if completed else "None listed"
    return f"""### Prerequisite Eligibility Check

Course to enroll in: {course}
Courses already completed: {completed_str}

### Retrieved Catalog Context
{catalog_context}

### Required Response Format

**Answer / Plan:**
Eligible / Not Eligible / Need More Info

**Why (requirements / prereqs satisfied):**
<List each prerequisite found in the catalog for {course}.
For each, state whether the student has completed it. Cite each [chunk_N].>

**Citations:**
<[chunk_N] Source: <file> | Page: <page>>

**Clarifying Questions (if needed):**
<Ask if grades are needed, or if a course is equivalent, etc.>

**Assumptions / Not in catalog:**
<Any info not found in the provided context.>
""".strip()


def build_course_plan_prompt(
    completed: List[str],
    program: str,
    term: str,
    max_credits: int,
    catalog_context: str,
    grades: Dict[str, str] | None = None,
) -> str:
    completed_str = ", ".join(completed) if completed else "None"
    grades_str = str(grades) if grades else "Not provided"
    max_cr = max_credits or "Not specified"

    return f"""### Course Plan Generation

Target Program/Major: {program}
Target Term: {term}
Max Credits: {max_cr}
Completed Courses: {completed_str}
Grades: {grades_str}

### Retrieved Catalog Context
{catalog_context}

### Required Response Format

**Answer / Plan:**
Proposed course list for {term}:
- Course Code: Course Name (N credits)
  Reason: <why this fits requirements + how prereqs are satisfied>

**Why (requirements / prereqs satisfied):**
<Which degree requirements each suggested course satisfies. Cite catalog [chunk_N].>

**Citations:**
<[chunk_N] Source: <file> | Section: <section name>>

**Clarifying Questions (if needed):**
None.

**Assumptions / Not in catalog:**
<Course availability by semester is not guaranteed by the catalog.
Please verify the schedule of classes with your registrar or advisor.
Any other assumptions listed here.>
""".strip()

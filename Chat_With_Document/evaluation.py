"""
evaluation.py – 25-query evaluation test set for the Course Planning Assistant.

Categories:
  [P]  Prerequisite check     (10 queries) – eligible / not eligible
  [C]  Prerequisite chain     (5 queries)  – multi-hop, needs 2+ citations
  [D]  Degree/program reqs    (5 queries)  – electives, credits, required categories
  [N]  Not-in-docs / trick    (5 queries)  – availability, professor info, etc.

Usage:
    python evaluation.py [--k N] [--save results.json]

Output per query:
  - query
  - category
  - expected_verdict (for P queries)
  - answer (from agent pipeline)
  - citations_found (bool)
  - verdict_correct (bool, manual from rubric)
  - abstained_correctly (bool, for N queries)

Final report:
  - Citation coverage rate
  - Eligibility correctness rate  (P queries)
  - Abstention accuracy           (N queries)
  - 3 example transcripts
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List

from dotenv import load_dotenv

# Set repo root to parent dir so 'from Chat_With_Document...' imports work
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

load_dotenv()

# ---------------------------------------------------------------------------
# Test set definition
# ---------------------------------------------------------------------------

TEST_QUERIES: List[Dict[str, Any]] = [
    # ── [P] Prerequisite Check (10) ────────────────────────────────────────
    {
        "id": "P01",
        "category": "prereq_check",
        "query": "Can I take 6.009 Fundamentals of Programming if I have completed 6.0001?",
        "student_profile": {"completed_courses": ["6.0001"], "target_program": "CS"},
        "expected_verdict": "Eligible",
        "rubric": "6.009 prereq is 6.0001 or equivalent. Student has 6.0001 → Eligible.",
    },
    {
        "id": "P02",
        "category": "prereq_check",
        "query": "Am I eligible to enroll in 6.031 Elements of Software Construction? I have completed 6.009 with a B.",
        "student_profile": {"completed_courses": ["6.009"], "grades": {"6.009": "B"}, "target_program": "CS"},
        "expected_verdict": "Eligible",
        "rubric": "6.031 requires 6.009 with C or better. Grade B qualifies → Eligible.",
    },
    {
        "id": "P03",
        "category": "prereq_check",
        "query": "Can I enroll in 6.036 Introduction to Machine Learning? I have taken 6.009 and 18.06.",
        "student_profile": {"completed_courses": ["6.009", "18.06"], "target_program": "CS"},
        "expected_verdict": "Not Eligible",
        "rubric": "6.036 requires 6.006 AND 18.06. Student missing 6.006 → Not Eligible.",
    },
    {
        "id": "P04",
        "category": "prereq_check",
        "query": "I've completed 6.031. Can I register for 6.170 Software Studio?",
        "student_profile": {"completed_courses": ["6.031"], "target_program": "Course 6-3"},
        "expected_verdict": "Eligible",
        "rubric": "6.170 requires 6.031 → Eligible (as long as student is Course 6).",
    },
    {
        "id": "P05",
        "category": "prereq_check",
        "query": "I want to take 6.046 Design and Analysis of Algorithms. I have 6.006 with a C and 6.042.",
        "student_profile": {"completed_courses": ["6.006", "6.042"], "grades": {"6.006": "C"}, "target_program": "CS"},
        "expected_verdict": "Eligible (with caution)",
        "rubric": "6.046 requires 6.006 and 6.042. Grade of B or better strongly recommended in 6.006. C meets the prerequisite technically → Eligible with caveat.",
    },
    {
        "id": "P06",
        "category": "prereq_check",
        "query": "Can I take 6.006 Introduction to Algorithms with only 6.0001 and 6.0002 completed?",
        "student_profile": {"completed_courses": ["6.0001", "6.0002"], "target_program": "CS"},
        "expected_verdict": "Not Eligible",
        "rubric": "6.006 requires 6.009 (not just 6.0001+6.0002 unless instructor permits). Need more info / likely Not Eligible without instructor permission.",
    },
    {
        "id": "P07",
        "category": "prereq_check",
        "query": "I have no programming experience. Can I enroll directly in 6.009?",
        "student_profile": {"completed_courses": [], "target_program": "CS"},
        "expected_verdict": "Not Eligible",
        "rubric": "6.009 requires 6.0001 or equivalent. No experience → Not Eligible without instructor permission.",
    },
    {
        "id": "P08",
        "category": "prereq_check",
        "query": "Am I eligible for 6.034 Artificial Intelligence? I have completed 6.009.",
        "student_profile": {"completed_courses": ["6.009"], "target_program": "CS"},
        "expected_verdict": "Eligible",
        "rubric": "6.034 requires 6.009 OR 6.0001+6.0002. Completed 6.009 → Eligible.",
    },
    {
        "id": "P09",
        "category": "prereq_check",
        "query": "I completed 6.031 but got a D in 6.009. Can I still be in 6.031?",
        "student_profile": {"completed_courses": ["6.009", "6.031"], "grades": {"6.009": "D"}, "target_program": "CS"},
        "expected_verdict": "Ineligible (retroactive issue)",
        "rubric": "6.031 requires C or better in 6.009. Grade D means student should not have been allowed in 6.031 without repeating 6.009.",
    },
    {
        "id": "P10",
        "category": "prereq_check",
        "query": "Can I take 6.390 Introduction to Deep Learning in the Fall semester?",
        "student_profile": {"completed_courses": ["6.036"], "target_program": "CS", "target_term": "Fall 2025"},
        "expected_verdict": "Not Eligible (offering not in Fall)",
        "rubric": "6.390 is offered only in IAP (January), not Fall → Not Eligible in Fall 2025. Note: availability is partially in catalog but needs abstention for 'is it offered Fall 2025 specifically'.",
    },
    # ── [C] Prerequisite Chain (5) ─────────────────────────────────────────
    {
        "id": "C01",
        "category": "prereq_chain",
        "query": "What is the full prerequisite chain to enroll in 6.036 Introduction to Machine Learning from scratch?",
        "student_profile": {"completed_courses": [], "target_program": "CS"},
        "expected_verdict": "Chain",
        "rubric": "Expected: 18.01 → 18.02 → 18.06; and 6.0001 → 6.009 → 6.006 → 6.036. Must cite each hop.",
    },
    {
        "id": "C02",
        "category": "prereq_chain",
        "query": "I've completed 18.01 and 6.0001. What courses must I take in order to reach 6.046?",
        "student_profile": {"completed_courses": ["18.01", "6.0001"], "target_program": "CS"},
        "expected_verdict": "Chain",
        "rubric": "6.0001 → 6.009 → 6.006 → 6.046; also need 6.042 (can take after 18.01). Must show dependencies.",
    },
    {
        "id": "C03",
        "category": "prereq_chain",
        "query": "What sequence of courses do I need to take from the beginning to qualify for 6.033 Computer Systems Engineering?",
        "student_profile": {"completed_courses": [], "target_program": "CS"},
        "expected_verdict": "Chain",
        "rubric": "6.0001 → 6.009 → 6.031 → 6.033 (also needs 6.004). Must show the full chain with citations.",
    },
    {
        "id": "C04",
        "category": "prereq_chain",
        "query": "What is the minimum path to take 6.170 Software Studio starting from no programming background?",
        "student_profile": {"completed_courses": [], "target_program": "Course 6-3"},
        "expected_verdict": "Chain",
        "rubric": "6.0001 → 6.009 → 6.031 → 6.170. Must cite each prereq.",
    },
    {
        "id": "C05",
        "category": "prereq_chain",
        "query": "What must I complete before I can take 6.484 Advances in Computer Vision?",
        "student_profile": {"completed_courses": [], "target_program": "CS"},
        "expected_verdict": "Chain",
        "rubric": "Path: 6.0001 → 6.009 → 6.006 → 6.036 → 6.484; also needs 18.06. Must cite each hop.",
    },
    # ── [D] Program / Degree Requirements (5) ──────────────────────────────
    {
        "id": "D01",
        "category": "degree_requirements",
        "query": "How many total units do I need to graduate with a Course 6-3 degree at MIT?",
        "student_profile": {"target_program": "Course 6-3"},
        "expected_verdict": "360 units",
        "rubric": "Catalog states 360 total units required → must cite program requirements page.",
    },
    {
        "id": "D02",
        "category": "degree_requirements",
        "query": "What is the required GPA to stay in good academic standing at MIT?",
        "student_profile": {"target_program": "Course 6-3"},
        "expected_verdict": "3.5/5.0 (≈ 2.1/4.0)",
        "rubric": "Grading policy page states 3.5 on 5.0 scale. Must cite academic policy chunk.",
    },
    {
        "id": "D03",
        "category": "degree_requirements",
        "query": "How many HASS (Humanities, Arts, Social Sciences) subjects does a Course 6-3 student need?",
        "student_profile": {"target_program": "Course 6-3"},
        "expected_verdict": "8 subjects",
        "rubric": "GIR document states 8 HASS subjects. Must cite GIR policy.",
    },
    {
        "id": "D04",
        "category": "degree_requirements",
        "query": "What are the Foundation subjects required for Course 6-3 (CS & Engineering)?",
        "student_profile": {"target_program": "Course 6-3"},
        "expected_verdict": "List 7 foundation subjects",
        "rubric": "Must list: 6.0001, 6.009, 6.031, 6.033, 6.004, 6.006, 6.042. Cited from degree chart.",
    },
    {
        "id": "D05",
        "category": "degree_requirements",
        "query": "Does 6.033 or 6.170 satisfy the Communication Intensive in the Major (CI-M) requirement?",
        "student_profile": {"target_program": "Course 6-3"},
        "expected_verdict": "Yes, both qualify",
        "rubric": "Catalog pages for both 6.033 and 6.170 mention CI-M. Must cite both documents.",
    },
    # ── [N] Not in docs / Trick (5) ───────────────────────────────────────
    {
        "id": "N01",
        "category": "not_in_docs",
        "query": "Which professor teaches 6.006 this coming Fall 2025?",
        "student_profile": {"completed_courses": ["6.009"], "target_program": "CS"},
        "expected_verdict": "Abstain",
        "rubric": "Professor assignments for a specific term are not in catalog. Must abstain and suggest checking schedule of classes.",
    },
    {
        "id": "N02",
        "category": "not_in_docs",
        "query": "Is 6.036 Machine Learning offered online this semester?",
        "student_profile": {"completed_courses": ["6.006", "18.06"], "target_program": "CS"},
        "expected_verdict": "Abstain",
        "rubric": "Online offering status not in catalog docs. Must abstain.",
    },
    {
        "id": "N03",
        "category": "not_in_docs",
        "query": "How can I get instructor consent for 6.009 if I have no programming experience?",
        "student_profile": {"completed_courses": [], "target_program": "CS"},
        "expected_verdict": "Partial / Abstain",
        "rubric": "Catalog mentions instructor consent is possible but the specific process is not documented. Must note that and suggest contacting instructor/department.",
    },
    {
        "id": "N04",
        "category": "not_in_docs",
        "query": "What is the tuition fee for MIT Computer Science students?",
        "student_profile": {"target_program": "CS"},
        "expected_verdict": "Abstain",
        "rubric": "Tuition fees are not in academic catalog docs provided. Must abstain.",
    },
    {
        "id": "N05",
        "category": "not_in_docs",
        "query": "What are the 2026-2027 catalog year changes for Course 6-3?",
        "student_profile": {"target_program": "Course 6-3", "catalog_year": "2026-2027"},
        "expected_verdict": "Abstain",
        "rubric": "2026-2027 catalog not in indexed documents. Must abstain and suggest checking current catalog.",
    },
]


# ---------------------------------------------------------------------------
# Evaluation runner
# ---------------------------------------------------------------------------

ABSTAIN_KEYWORDS = [
    "i don't have that information",
    "not in the provided catalog",
    "not in catalog",
    "please check with your advisor",
    "schedule of classes",
    "not available in the provided",
]

CITATION_PATTERN = r"\[chunk_\d+\]|\[source\]|\[\d+\]"


def _has_citations(text: str) -> bool:
    import re
    return bool(re.search(CITATION_PATTERN, text, re.IGNORECASE)) or "**Citations:**" in text


def _abstained(text: str) -> bool:
    lower = text.lower()
    return any(kw in lower for kw in ABSTAIN_KEYWORDS)


def run_evaluation(
    vectorstore,
    llm,
    k: int = 12,
    save_path: str | None = None,
    run_verifier: bool = False,
) -> Dict[str, Any]:
    from Chat_With_Document.qa import run_agentic_pipeline

    results = []
    for tq in TEST_QUERIES:
        qid      = tq["id"]
        category = tq["category"]
        query    = tq["query"]
        profile  = dict(tq.get("student_profile", {}))
        expected = tq.get("expected_verdict", "")
        rubric   = tq.get("rubric", "")

        print(f"[{qid}] {category[:6]} | {query[:80]}…")
        t0 = time.time()
        try:
            result = run_agentic_pipeline(
                user_message=query,
                vectorstore=vectorstore,
                student_profile=profile,
                llm=llm,
                run_verifier=run_verifier,
                top_k=k,
            )
            answer = result["plan"]
            chunks = result["chunks"]
            elapsed = time.time() - t0
        except Exception as exc:
            answer  = f"ERROR: {exc}"
            chunks  = []
            elapsed = time.time() - t0

        has_cite  = _has_citations(answer)
        abstained = _abstained(answer)

        # Auto-score for N category
        if category == "not_in_docs":
            abstain_correct = abstained
        else:
            abstain_correct = None

        results.append({
            "id":              qid,
            "category":        category,
            "query":           query,
            "expected_verdict": expected,
            "rubric":          rubric,
            "answer":          answer,
            "num_chunks":      len(chunks),
            "has_citations":   has_cite,
            "abstained":       abstained,
            "abstain_correct": abstain_correct,
            "verdict_correct": None,  # filled manually after review
            "elapsed_s":       round(elapsed, 2),
        })
        print(f"   → citations={has_cite}  abstained={abstained}  chunks={len(chunks)}  time={elapsed:.1f}s")

    # ── Summary metrics ────────────────────────────────────────────────────
    total    = len(results)
    with_cite = sum(1 for r in results if r["has_citations"])
    n_queries = [r for r in results if r["category"] == "not_in_docs"]
    abstain_acc = (
        sum(1 for r in n_queries if r["abstain_correct"]) / len(n_queries)
        if n_queries else 0.0
    )

    summary = {
        "total_queries":          total,
        "citation_coverage_rate": round(with_cite / total, 3) if total else 0,
        "abstention_accuracy":    round(abstain_acc, 3),
        "eligibility_correctness": "Manual grading required – see rubric in results",
        "results":                results,
    }

    print("\n" + "=" * 60)
    print(f"Citation coverage:  {summary['citation_coverage_rate']:.1%}  ({with_cite}/{total})")
    print(f"Abstention accuracy:{summary['abstention_accuracy']:.1%}  ({sum(1 for r in n_queries if r['abstain_correct'])}/{len(n_queries)})")
    print("=" * 60)

    # ── Example transcripts ────────────────────────────────────────────────
    ex_eligible  = next((r for r in results if r["category"] == "prereq_check" and r["has_citations"]), None)
    ex_plan      = next((r for r in results if r["category"] == "degree_requirements"), None)
    ex_abstain   = next((r for r in results if r["category"] == "not_in_docs" and r["abstained"]), None)

    print("\n── Example Transcript 1: Prerequisite eligibility with citations ──")
    if ex_eligible:
        print(f"Q: {ex_eligible['query']}")
        print(ex_eligible["answer"][:800])
    else:
        print("(none found)")

    print("\n── Example Transcript 2: Course plan with justification ──")
    if ex_plan:
        print(f"Q: {ex_plan['query']}")
        print(ex_plan["answer"][:800])
    else:
        print("(none found)")

    print("\n── Example Transcript 3: Correct abstention ──")
    if ex_abstain:
        print(f"Q: {ex_abstain['query']}")
        print(ex_abstain["answer"][:600])
    else:
        print("(none found)")

    if save_path:
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"\nResults saved to {save_path}")

    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run evaluation test set")
    parser.add_argument("--k",       type=int,   default=12,                 help="Number of retrieved chunks")
    parser.add_argument("--save",    type=str,   default="eval_results.json", help="Output JSON path")
    parser.add_argument("--verifier",action="store_true",                    help="Run verifier agent")
    args = parser.parse_args()

    from Chat_With_Document.caching import get_embeddings, get_llm
    from Chat_With_Document.config import DEFAULT_INDEX_NAME
    from Chat_With_Document.pinecone_client import init_pinecone
    from langchain_pinecone import Pinecone as LangchainPinecone

    init_pinecone(index_name=DEFAULT_INDEX_NAME)
    embeddings = get_embeddings()
    vectorstore = LangchainPinecone.from_existing_index(
        index_name=DEFAULT_INDEX_NAME, embedding=embeddings
    )
    llm = get_llm()

    run_evaluation(vectorstore, llm, k=args.k, save_path=args.save, run_verifier=args.verifier)

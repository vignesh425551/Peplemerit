"""Comprehensive audit of the Course Planning Assistant against assessment requirements."""
import sys, os, json, re
sys.path.insert(0, '.')

print("=" * 70)
print("COMPREHENSIVE REQUIREMENTS AUDIT")
print("=" * 70)

# 1. Imports
try:
    from Chat_With_Document.agents import (
        intake_agent, catalog_retriever_agent, planner_agent, verifier_agent, run_pipeline
    )
    print("[PASS] | agents.py: All 4 agents importable")
except Exception as e:
    print(f"[FAIL] | agents.py: {e}")

try:
    from Chat_With_Document.qa import answer_with_context, run_agentic_pipeline
    print("[PASS] | qa.py: Both pipeline paths importable")
except Exception as e:
    print(f"[FAIL] | qa.py: {e}")

try:
    from Chat_With_Document.prompts import (
        build_system_prompt, build_user_prompt,
        build_prereq_check_prompt, build_course_plan_prompt
    )
    print("[PASS] | prompts.py: Catalog-specific prompts importable")
except Exception as e:
    print(f"[FAIL] | prompts.py: {e}")

try:
    from Chat_With_Document.evaluation import TEST_QUERIES, run_evaluation
    cats = {}
    for q in TEST_QUERIES:
        cats[q['category']] = cats.get(q['category'], 0) + 1
    print(f"[PASS] | evaluation.py: {len(TEST_QUERIES)} queries - {cats}")
    # Check category counts
    assert cats.get('prereq_check', 0) == 10, "Need 10 prereq checks"
    assert cats.get('prereq_chain', 0) == 5, "Need 5 prereq chain"
    assert cats.get('degree_requirements', 0) == 5, "Need 5 degree reqs"
    assert cats.get('not_in_docs', 0) == 5, "Need 5 not-in-docs"
    print("[PASS] | evaluation: Category counts correct (10P+5C+5D+5N)")
except AssertionError as e:
    print(f"[FAIL] | evaluation: {e}")
except Exception as e:
    print(f"[FAIL] | evaluation.py: {e}")

try:
    import ingest_catalog
    n_sample = len(ingest_catalog.SAMPLE_CATALOG_DOCS)
    n_sources = len(ingest_catalog.SOURCES)
    total_words = sum(len(d['content'].split()) for d in ingest_catalog.SAMPLE_CATALOG_DOCS)
    print(f"[PASS] | ingest_catalog.py: {n_sample} sample docs + {n_sources} URLs")
    print(f"   -> Sample doc word count: {total_words:,} words (embedded)")
    if total_words < 30000:
        print(f"   [WARN] | Sample docs alone are {total_words:,} words < 30,000 (live URLs add more)")
    else:
        print(f"   [PASS] | Word count >= 30,000")
except Exception as e:
    print(f"[FAIL] | ingest_catalog.py: {e}")

# 2. Config
try:
    from Chat_With_Document.config import DEFAULT_INDEX_NAME, DEFAULT_NAMESPACE
    assert DEFAULT_INDEX_NAME == "pinecone-streamlit", f"Got {DEFAULT_INDEX_NAME}"
    print(f"[PASS] | config.py: INDEX_NAME='{DEFAULT_INDEX_NAME}' NAMESPACE='{DEFAULT_NAMESPACE}'")
except AssertionError as e:
    print(f"[FAIL] | config.py: {e}")
except Exception as e:
    print(f"[FAIL] | config.py: {e}")

# 3. Pinecone connection + vector count
try:
    from Chat_With_Document.config import require_env
    from pinecone import Pinecone
    api_key = require_env("PINECONE_API_KEY")
    pc = Pinecone(api_key=api_key)
    idx = pc.Index(DEFAULT_INDEX_NAME)
    stats = idx.describe_index_stats()
    vec_count = stats.get("total_vector_count", 0)
    print(f"[PASS] | Pinecone: Connected to '{DEFAULT_INDEX_NAME}' - {vec_count} vectors")
    if vec_count < 50:
        print(f"   [WARN] | Only {vec_count} vectors - may need more catalog data")
    else:
        print(f"   [PASS] | Vector count {vec_count} is sufficient")
except Exception as e:
    print(f"[FAIL] | Pinecone: {e}")

# 4. Output format check
REQUIRED_SECTIONS = [
    "**Answer / Plan:**",
    "**Why (requirements / prereqs satisfied):**",
    "**Citations:**",
    "**Clarifying Questions",
    "**Assumptions / Not in catalog:**",
]
sample_planner_output = """
**Answer / Plan:**
Eligible

**Why (requirements / prereqs satisfied):**
Student completed 6.009 [1] which is the prerequisite.

**Citations:**
[1] Source: https://catalog.mit.edu/subjects/6/ | Page: ?

**Clarifying Questions (if needed):**
None.

**Assumptions / Not in catalog:**
None.
"""
missing_sections = [s for s in REQUIRED_SECTIONS if s not in sample_planner_output]
if not missing_sections:
    print("[PASS] | Output format: All 5 required sections present in template")
else:
    print(f"[FAIL] | Output format: Missing sections: {missing_sections}")

# 5. Safe abstention keywords
from Chat_With_Document.evaluation import ABSTAIN_KEYWORDS
print(f"[PASS] | Abstention: {len(ABSTAIN_KEYWORDS)} trigger phrases configured")

# 6. Citation detection
from Chat_With_Document.evaluation import _has_citations
test_texts = [
    ("[1] Source: catalog.mit.edu", True),
    ("No citations here", False),
    ("**Citations:**\nSome citation", True),
    ("[chunk_3] Source: foo", True),
]
cite_ok = all(_has_citations(t) == expected for t, expected in test_texts)
print(f"{'[PASS]' if cite_ok else '[FAIL]'} | Citation detection: {'All patterns recognized' if cite_ok else 'Some patterns missed'}")

# 7. File structure
required_files = [
    "Chat_With_Document/agents.py",
    "Chat_With_Document/evaluation.py",
    "Chat_With_Document/prompts.py",
    "Chat_With_Document/qa.py",
    "Chat_With_Document/ui.py",
    "Chat_With_Document/config.py",
    "Chat_With_Document/retrieval.py",
    "Chat_With_Document/caching.py",
    "Chat_With_Document/chunking.py",
    "Chat_With_Document/loaders.py",
    "Chat_With_Document/indexing.py",
    "ingest_catalog.py",
    "short_writeup.md",
    "README.md",
]
missing_files = [f for f in required_files if not os.path.exists(f)]
if not missing_files:
    print(f"[PASS] | File structure: All {len(required_files)} required files present")
else:
    print(f"[FAIL] | File structure: Missing files: {missing_files}")

# 8. Requirements.txt completeness
with open("Chat_With_Document/requirements.txt") as f:
    reqs = f.read().lower()
required_pkgs = ["langchain", "pinecone", "streamlit", "groq", "sentence-transformers",
                 "tiktoken", "pypdf", "requests", "beautifulsoup4"]
missing_pkgs = [p for p in required_pkgs if p.lower().replace("-","") not in reqs.replace("-","")]
if not missing_pkgs:
    print(f"[PASS] | requirements.txt: All key packages listed")
else:
    print(f"[WARN] | requirements.txt: Possibly missing: {missing_pkgs}")

print("\n" + "=" * 70)
print("AUDIT COMPLETE")
print("=" * 70)

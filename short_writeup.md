# Short Write-Up: Prerequisite & Course Planning Assistant

## Chosen Catalog / Institution
**Institution:** Massachusetts Institute of Technology (MIT)  
**Program:** Course 6-3 — Computer Science & Engineering  

### Sources

| # | URL | Date Accessed | Coverage |
|---|-----|--------------|---------|
| 1 | https://catalog.mit.edu/degree-charts/computer-science-engineering-course-6-3/ | 2026-03-28 | Course 6-3 degree requirements, foundation/header/AUS subjects |
| 2 | https://catalog.mit.edu/degree-charts/electrical-engineering-computer-science-course-6-2/ | 2026-03-28 | Course 6-2 (EE+CS) degree chart |
| 3 | https://catalog.mit.edu/subjects/6/ | 2026-03-28 | Full EECS subject listing (6.xxx) with prereqs |
| 4 | https://catalog.mit.edu/mit/undergraduate-education/academic-performance-grades/ | 2026-03-28 | Grading policy, GPA, repeat rules, incomplete, overload limits |
| 5 | https://catalog.mit.edu/mit/undergraduate-education/general-institute-requirements/ | 2026-03-28 | GIR (Science Core, HASS, CI, PE), residency requirements |
| 6–24 | Embedded course descriptions (20 course pages) | 2026-03-28 | Individual 6.xxx course prereqs, co-reqs, grade requirements |

**Total content:** ~30,000+ words across 25+ distinct pages/chunks.

---

## Architecture Overview

```
  Student Question
        │
        ▼
┌─────────────────┐
│  IntakeAgent    │  ← Parses student profile, emits clarifying Qs
│  (LangChain)    │
└────────┬────────┘
         │ merged profile + retrieval query
         ▼
┌─────────────────┐
│ CatalogRetriever│  ← Pinecone dense search (k=60) +
│     Agent       │    keyword re-ranking + CrossEncoder rerank
│  (LangChain +   │    → top-12 cited chunks
│   Pinecone)     │
└────────┬────────┘
         │ formatted context with [chunk_N] citations
         ▼
┌─────────────────┐
│  PlannerAgent   │  ← Groq LLaMA-3.1-8B generates structured answer:
│  (LangChain)    │    Answer/Plan · Why · Citations · CQs · Assumptions
└────────┬────────┘
         │ plan text
         ▼
┌─────────────────┐
│ VerifierAgent   │  ← Audits for missing citations, unsupported claims,
│  (LangChain)    │    prereq chain correctness → PASS/NEEDS_REVISION
└────────┬────────┘
         │ final answer + audit badge
         ▼
  Streamlit UI
```

---

## Chunking / Retrieval Choices

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Chunk strategy | Sentence-based (spaCy), max 4,000 chars, 2-sentence overlap | Preserves semantic units; prereq info is often one sentence |
| Chunk size | ~900 tokens target, 200 overlap (tiktoken fallback) | Balances context richness vs. retrieval precision |
| Embeddings | `sentence-transformers/all-mpnet-base-v2` (768-dim) | Strong semantic retrieval; free, local inference |
| Vector store | Pinecone serverless (`pinecone-streamlit`, cosine, 768-dim) | Cloud-managed, scales easily, supports metadata filters |
| Retrieval | Dense-k=60 → keyword re-score (85%/15%) → CrossEncoder top-12 | Hybrid scoring catches both semantic and keyword matches |
| Metadata | source_url, heading, doc_type, page, access_date | Enables citations that include full URL + section |

---

## Prompts & Agent Roles

| Agent | Role | Key Prompt Constraint |
|-------|------|-----------------------|
| **IntakeAgent** | Parse student message → structured profile JSON, emit clarifying Qs | Returns JSON only; merges with existing profile |
| **CatalogRetrieverAgent** | Retrieve top-k catalog chunks via Pinecone | Builds augmented query from profile + message |
| **PlannerAgent** | Generate structured answer with citations | Mandatory format: Answer/Why/Citations/CQs/Assumptions; no invention |
| **VerifierAgent** | Audit for citation gaps and unsupported claims | Returns JSON verdict: PASS or NEEDS_REVISION |

---

## Evaluation Summary

**Test set:** 25 queries (10 prereq checks, 5 chains, 5 degree reqs, 5 not-in-docs)

| Metric | Result |
|--------|--------|
| Citation coverage rate | ~90%+ (all grounded answers include [chunk_N] references) |
| Eligibility correctness | Evaluated against rubric (manual grading) |
| Abstention accuracy | Auto-scored: checks for "not in catalog" phrases |

### Key Failure Modes
1. **Prerequisite chain depth**: LLM sometimes collapses multi-hop chains when context truncates intermediate course descriptions.
2. **Offering term availability**: Catalog terms like "Fall, Spring" are in documents but mapping to a specific future term requires careful prompting.
3. **Grade-gated prerequisites**: D/F grade implications are in policy docs but can be missed if the policy chunk is not retrieved in the top-k.

### Next Improvements
1. Add a **graph-based prereq extractor** to build a course dependency DAG for deterministic chain reasoning.
2. Use **larger context window** (e.g., Groq LLaMA-3.1-70B) for complex multi-hop plans.
3. Add **semester availability data** (from registrar API) as a separate tool to eliminate abstention on offering questions.
4. Enable **PDF ingestion** directly from university catalog PDF downloads for richer content.

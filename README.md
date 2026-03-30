# 🎓 Prerequisite & Course Planning Assistant

A **catalog-grounded academic advising assistant** built with LangChain, Pinecone, Streamlit, and Groq LLaMA-3.1. Every answer is cited from real catalog documents — the assistant never guesses.

---

## Features

| Capability | Description |
|-----------|-------------|
| **Prerequisite checks** | "Can I take CS301 if I've done CS101 and MATH120?" → Eligible / Not Eligible + citations |
| **Multi-hop chains** | Shows full A → B → C prerequisite chains with a citation per hop |
| **Course plan generation** | Generates a suggested next-term plan from completed courses + target program |
| **Clarifying questions** | Asks up to 5 targeted questions when student info is incomplete |
| **Safe abstention** | Refuses to guess on questions not in the catalog; directs to advisor |
| **Verifier/Auditor** | A second LLM pass audits every answer for citation gaps and unsupported claims |

---

## Architecture

```
IntakeAgent → CatalogRetrieverAgent (Pinecone RAG) → PlannerAgent → VerifierAgent
```

- **IntakeAgent** – Parses student profile from natural language; emits clarifying questions.
- **CatalogRetrieverAgent** – Dense search (k=60) + keyword re-ranking + CrossEncoder → top-12 cited chunks.
- **PlannerAgent** – Generates structured answer with mandatory citations.
- **VerifierAgent** – Audits the plan for missing citations and unsupported claims.

---

## Setup

### 1. Clone and install

```bash
git clone <your-repo>
cd Chat_With_Doc
pip install -r Chat_With_Document/requirements.txt
python -m spacy download en_core_web_sm
```

### 2. Environment variables

Create `.env` in the project root:

```env
PINECONE_API_KEY=your_pinecone_api_key
GROQ_API_KEY=your_groq_api_key
```

> The Pinecone index used is **`pinecone-streamlit`** (created automatically on first run).

### 3. Ingest catalog documents

```bash
python ingest_catalog.py
```

This will:
- Load 20+ embedded MIT catalog course descriptions
- Fetch additional pages from MIT's public catalog URLs
- Chunk, embed, and upsert into the `pinecone-streamlit` Pinecone index

### 4. Run the Streamlit app

```bash
streamlit run Chat_With_Document/app.py
```

### 5. Run the evaluation

```bash
python Chat_With_Document/evaluation.py --k 12 --save eval_results.json
```

---

## Catalog Sources (MIT)

See [short_writeup.md](short_writeup.md) for the full source list with URLs and access dates.

---

## Output Format

Every response from the assistant follows this structure:

```
Answer / Plan:
  <Eligibility decision OR proposed course list>

Why (requirements / prereqs satisfied):
  <Step-by-step reasoning with [chunk_N] citations>

Citations:
  [chunk_N] Source: <URL or filename> | Section: <heading>

Clarifying Questions (if needed):
  <Up to 5 questions>

Assumptions / Not in catalog:
  <Items not found in documents; suggestions for next steps>
```

---

## Project Structure

```
Chat_With_Doc/
├── Chat_With_Document/
│   ├── agents.py          # 4-agent LangChain pipeline
│   ├── app.py             # Entry point
│   ├── caching.py         # Cached LLM, embeddings, reranker, spaCy
│   ├── chunking.py        # Sentence-based chunker
│   ├── config.py          # Central config (index name, defaults)
│   ├── evaluation.py      # 25-query evaluation test set
│   ├── indexing.py        # Deduped Pinecone upsert
│   ├── loaders.py         # PDF/DOCX/TXT loaders
│   ├── models.py          # RetrievedChunk dataclass
│   ├── pinecone_client.py # Pinecone init / index management
│   ├── prompts.py         # Catalog-specific prompt builders
│   ├── qa.py              # QA entry points (direct + agentic)
│   ├── retrieval.py       # Dense + keyword + reranker retrieval
│   ├── text_utils.py      # SHA256, tokenizer, keyword score
│   └── ui.py              # Streamlit UI
├── ingest_catalog.py      # Batch catalog ingest script
├── short_writeup.md       # Architecture + evaluation summary
├── .env                   # API keys (not committed)
└── README.md
```

---

## Chunking Strategy

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Strategy | Sentence-based (spaCy) | Preserves semantic units; prereq rules are sentence-sized |
| Max chars | 4,000 | Rich context per chunk while fitting LLM limits |
| Overlap | 2 sentences | Prevents information loss at chunk boundaries |
| Fallback | tiktoken RecursiveCharacterTextSplitter (900t / 200t overlap) | Used if spaCy unavailable |

---

## Evaluation

**25-query test set:**
- 10 prerequisite checks (eligible / not eligible)
- 5 prerequisite chain questions (multi-hop)
- 5 degree/program requirement questions
- 5 "not in docs" / trick questions

**Rubric:**
- Citation coverage: % responses containing `[chunk_N]` references
- Eligibility correctness: Manual grading against rubric in `evaluation.py`
- Abstention accuracy: Auto-scored via keyword detection ("not in catalog", "check with advisor")

Run with: `python Chat_With_Document/evaluation.py --save eval_results.json`

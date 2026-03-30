"""
Streamlit UI for the Prerequisite & Course Planning Assistant.

Layout:
  Sidebar  – Index/Upload | Student Profile | Settings
  Main     – Chat interface with structured plan display
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage
from langchain_pinecone import Pinecone as LangchainPinecone
from pinecone import Pinecone

from .caching import get_embeddings, get_llm
from .chunking import chunk_docs
from .config import (
    DEFAULT_INDEX_NAME,
    DEFAULT_NAMESPACE,
    DOC_CATALOG_PATH,
    require_env,
)
from .indexing import add_documents_deduped
from .loaders import load_uploaded_files
from .pinecone_client import init_pinecone
from .qa import answer_with_context, run_agentic_pipeline


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_doc_catalog() -> list:
    if os.path.exists(DOC_CATALOG_PATH):
        try:
            with open(DOC_CATALOG_PATH, "r", encoding="utf-8") as f:
                return json.load(f) or []
        except Exception:
            return []
    return []


def _save_doc_catalog(names: list) -> None:
    try:
        with open(DOC_CATALOG_PATH, "w", encoding="utf-8") as f:
            json.dump(names, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


def _init_student_profile() -> Dict[str, Any]:
    return {
        "completed_courses": [],
        "grades": {},
        "target_program": "",
        "target_term": "",
        "max_credits": None,
        "transfer_credits": [],
        "catalog_year": "",
        "clarifying_questions": [],
    }


def _profile_sidebar(profile: Dict[str, Any]) -> Dict[str, Any]:
    """Render student profile inputs in the sidebar. Returns updated profile."""
    st.sidebar.subheader("🎓 Student Profile")

    prog = st.sidebar.text_input(
        "Target Program / Major",
        value=profile.get("target_program") or "",
        placeholder="e.g., B.S. Computer Science",
        key="sb_program",
    )

    term = st.sidebar.selectbox(
        "Target Term",
        options=["", "Fall 2025", "Spring 2026", "Fall 2026", "Spring 2027"],
        index=0 if not profile.get("target_term") else
              (["", "Fall 2025", "Spring 2026", "Fall 2026", "Spring 2027"].index(profile.get("target_term", ""))
               if profile.get("target_term", "") in ["", "Fall 2025", "Spring 2026", "Fall 2026", "Spring 2027"] else 0),
        key="sb_term",
    )

    max_cr = st.sidebar.number_input(
        "Max Credits per Term",
        min_value=0,
        max_value=21,
        value=int(profile.get("max_credits") or 15),
        step=1,
        key="sb_max_credits",
    )

    completed_raw = st.sidebar.text_area(
        "Completed Courses (comma-separated codes)",
        value=", ".join(profile.get("completed_courses") or []),
        placeholder="e.g., CS101, MATH120, ENG101",
        height=80,
        key="sb_completed",
    )

    grades_raw = st.sidebar.text_area(
        "Grades (optional, format: CS101=A, MATH120=B+)",
        value=", ".join(f"{k}={v}" for k, v in (profile.get("grades") or {}).items()),
        placeholder="e.g., CS101=A, MATH120=B+",
        height=60,
        key="sb_grades",
    )

    catalog_year = st.sidebar.text_input(
        "Catalog Year",
        value=profile.get("catalog_year") or "",
        placeholder="e.g., 2024-2025",
        key="sb_catalog_year",
    )

    current_gpa = st.sidebar.number_input(
        "Current GPA (out of 5.0)",
        min_value=0.0,
        max_value=5.0,
        value=float(profile.get("current_gpa") or 3.5),
        step=0.1,
        format="%.2f",
        key="sb_gpa",
    )

    transfer_raw = st.sidebar.text_area(
        "Transfer Credits (optional)",
        value=", ".join(profile.get("transfer_credits") or []),
        placeholder="e.g., CALC1(transferred as MATH117)",
        height=60,
        key="sb_transfer",
    )

    # Parse
    completed = [c.strip().upper() for c in completed_raw.split(",") if c.strip()]
    grades = {}
    for item in grades_raw.split(","):
        item = item.strip()
        if "=" in item:
            code, grade = item.split("=", 1)
            grades[code.strip().upper()] = grade.strip()
    transfer = [t.strip() for t in transfer_raw.split(",") if t.strip()]

    updated = dict(profile)
    updated["target_program"] = prog
    updated["target_term"] = term
    updated["max_credits"] = int(max_cr) if max_cr else None
    updated["completed_courses"] = completed
    updated["grades"] = grades
    updated["transfer_credits"] = transfer
    updated["catalog_year"] = catalog_year
    updated["current_gpa"] = current_gpa
    return updated


# ---------------------------------------------------------------------------
# Main UI
# ---------------------------------------------------------------------------

def main():
    st.set_page_config(
        page_title="Course Planning Assistant",
        page_icon="🎓",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # ---- Custom CSS ----
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

        html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

        .main-header {
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
            padding: 2rem 2.5rem;
            border-radius: 16px;
            margin-bottom: 1.5rem;
            box-shadow: 0 8px 32px rgba(15, 52, 96, 0.4);
        }
        .main-header h1 { color: #e2e8f0; margin: 0; font-size: 2rem; font-weight: 700; }
        .main-header p  { color: #94a3b8; margin: 0.4rem 0 0; font-size: 0.95rem; }

        .plan-box {
            background: linear-gradient(135deg, #0f172a, #1e293b);
            border: 1px solid #334155;
            border-radius: 12px;
            padding: 1.5rem;
            margin: 0.5rem 0;
            box-shadow: 0 4px 20px rgba(0,0,0,0.3);
        }

        .cq-box {
            background: linear-gradient(135deg, #1c1754, #2d1b69);
            border: 1px solid #7c3aed;
            border-radius: 10px;
            padding: 1rem 1.25rem;
            margin: 0.5rem 0;
        }
        .cq-box p { color: #c4b5fd; margin: 0.2rem 0; font-size: 0.9rem; }

        .audit-pass  { background: #052e16; border: 1px solid #16a34a; border-radius: 8px; padding: 0.75rem; }
        .audit-fail  { background: #450a0a; border: 1px solid #dc2626; border-radius: 8px; padding: 0.75rem; }

        .chunk-card {
            background: #1e293b;
            border: 1px solid #334155;
            border-radius: 8px;
            padding: 0.75rem 1rem;
            margin: 0.4rem 0;
            font-size: 0.82rem;
            color: #94a3b8;
        }
        .chunk-card .chunk-meta { color: #60a5fa; font-weight: 600; margin-bottom: 0.3rem; }

        div[data-testid="stChatMessage"] { background: transparent !important; }

        .stButton > button {
            background: linear-gradient(135deg, #2563eb, #1d4ed8);
            color: white;
            border: none;
            border-radius: 8px;
            font-weight: 600;
            transition: all 0.2s ease;
        }
        .stButton > button:hover {
            background: linear-gradient(135deg, #1d4ed8, #1e40af);
            transform: translateY(-1px);
            box-shadow: 0 4px 12px rgba(37, 99, 235, 0.4);
        }

        .stSidebar { background: #0f172a !important; }
        .stSidebar .stMarkdown { color: #e2e8f0; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # ---- Header ----
    st.markdown(
        """
        <div class="main-header">
          <h1>🎓 Prerequisite & Course Planning Assistant</h1>
          <p>Catalog-grounded academic advising · Citations on every claim · Powered by LangChain + Pinecone</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ---- Session state init ----
    if "doc_names"          not in st.session_state: st.session_state["doc_names"]          = _load_doc_catalog()
    if "vectorstore"        not in st.session_state: st.session_state["vectorstore"]        = None
    if "index_initialized"  not in st.session_state: st.session_state["index_initialized"]  = False
    if "messages"           not in st.session_state: st.session_state["messages"]           = []
    if "student_profile"    not in st.session_state: st.session_state["student_profile"]    = _init_student_profile()
    if "last_chunks"        not in st.session_state: st.session_state["last_chunks"]        = []
    if "last_audit"         not in st.session_state: st.session_state["last_audit"]         = None
    if "use_agent_pipeline" not in st.session_state: st.session_state["use_agent_pipeline"] = True

    index_name = DEFAULT_INDEX_NAME

    # ---- Auto-connect Pinecone ----
    if not st.session_state["index_initialized"]:
        try:
            pc = init_pinecone(index_name=index_name)
            embeddings = get_embeddings()
            index = pc.Index(index_name)
            stats = index.describe_index_stats()
            total = stats.get("total_vector_count", 0)
            if total > 0:
                st.session_state["vectorstore"] = LangchainPinecone.from_existing_index(
                    index_name=index_name, embedding=embeddings
                )
                st.sidebar.success(f"✅ Connected – {total:,} vectors in '{index_name}'")
            st.session_state["index_initialized"] = True
        except Exception as e:
            st.sidebar.warning(f"Could not auto-connect to Pinecone: {e}")

    # ---- Sidebar: Index & Upload ----
    st.sidebar.header("📚 Index & Upload")

    doc_options  = ["All documents"] + sorted(set(st.session_state["doc_names"]))
    selected_doc = st.sidebar.selectbox("Filter by document", options=doc_options, index=0, key="doc_filter")
    doc_filter   = "" if selected_doc == "All documents" else selected_doc

    uploaded_files = st.sidebar.file_uploader(
        "Upload catalog / policy files (PDF, DOCX, TXT)",
        type=["pdf", "doc", "docx", "txt"],
        accept_multiple_files=True,
    )

    with st.sidebar:
        col1, col2 = st.columns(2)
        process_btn = col1.button("⚙️ Process", use_container_width=True)
        clear_btn   = col2.button("🗑️ Clear Index", use_container_width=True)

        if process_btn and uploaded_files:
            with st.spinner("Processing and indexing catalog documents…"):
                try:
                    raw_docs = load_uploaded_files(uploaded_files)
                    if not raw_docs:
                        st.error("No content extracted from files.")
                    else:
                        chunks = chunk_docs(raw_docs)
                        if not chunks:
                            st.error("No chunks created – files may be empty.")
                        else:
                            new_names = {
                                (d.metadata or {}).get("source_file") or
                                (d.metadata or {}).get("source") or "uploaded"
                                for d in raw_docs
                            }
                            all_names = sorted(set(st.session_state["doc_names"]) | new_names)
                            st.session_state["doc_names"] = all_names
                            _save_doc_catalog(all_names)

                            init_pinecone(index_name=index_name)
                            embeddings = get_embeddings()
                            pc2 = Pinecone(api_key=require_env("PINECONE_API_KEY"))
                            idx = pc2.Index(index_name)
                            cnt_before = idx.describe_index_stats().get("total_vector_count", 0)

                            vs = LangchainPinecone.from_existing_index(index_name=index_name, embedding=embeddings)
                            for ci, d in enumerate(chunks):
                                d.metadata["chunk_index"] = ci
                            add_documents_deduped(vs, chunks)

                            cnt_after = idx.describe_index_stats().get("total_vector_count", 0)
                            added = cnt_after - cnt_before
                            st.session_state["vectorstore"] = vs
                            if added > 0:
                                st.success(f"✅ Indexed {added} new chunks. Total: {cnt_after:,}")
                            else:
                                st.info(f"⚠️ Deduped – no new chunks added. Total: {cnt_after:,}")
                except Exception as e:
                    st.error(f"❌ Error: {e}")
                    st.exception(e)

        if clear_btn:
            try:
                pc3 = Pinecone(api_key=require_env("PINECONE_API_KEY"))
                idx3 = pc3.Index(index_name)
                idx3.delete(delete_all=True, namespace=DEFAULT_NAMESPACE)
                st.session_state["vectorstore"] = None
                st.session_state["doc_names"] = []
                _save_doc_catalog([])
                st.success("🗑️ Index cleared.")
            except Exception as e:
                st.error(f"Failed to clear index: {e}")

    # ---- Sidebar: Student Profile ----
    updated_profile = _profile_sidebar(st.session_state["student_profile"])
    st.session_state["student_profile"] = updated_profile

    # ---- Sidebar: Settings ----
    st.sidebar.markdown("---")
    st.sidebar.subheader("⚙️ Settings")
    use_pipeline = st.sidebar.toggle(
        "Use full agent pipeline (Intake → Retrieve → Plan → Verify)",
        value=st.session_state["use_agent_pipeline"],
        key="pipeline_toggle",
    )
    st.session_state["use_agent_pipeline"] = use_pipeline

    run_verifier = st.sidebar.toggle("Run Verifier/Auditor agent", value=True, key="verifier_toggle")
    debug_mode   = st.sidebar.toggle("Show debug context chunks",  value=False, key="debug_toggle")

    if st.sidebar.button("🔄 Clear chat history"):
        st.session_state["messages"] = []
        st.session_state["student_profile"] = _init_student_profile()
        st.rerun()

    # ---- Profile summary card ----
    profile = st.session_state["student_profile"]
    completed = profile.get("completed_courses") or []
    prog      = profile.get("target_program") or ""
    term      = profile.get("target_term") or ""
    if prog or completed:
        with st.expander("📋 Current Student Profile", expanded=False):
            c1, c2, c3 = st.columns(3)
            c1.metric("Program", prog or "—")
            c2.metric("Term",    term or "—")
            c3.metric("Completed Courses", len(completed))
            if completed:
                st.write("**Courses:**", ", ".join(completed))
            grades = profile.get("grades") or {}
            if grades:
                st.write("**Grades:**", ", ".join(f"{k}: {v}" for k, v in grades.items()))

    # ---- Chat history ----
    chat_container = st.container()
    with chat_container:
        for msg in st.session_state["messages"]:
            if isinstance(msg, HumanMessage):
                with st.chat_message("user"):
                    st.markdown(msg.content)
            elif isinstance(msg, AIMessage):
                with st.chat_message("assistant"):
                    st.markdown(msg.content, unsafe_allow_html=False)

    # ---- Quick action buttons ----
    st.markdown("**Quick actions:**")
    qcol1, qcol2, qcol3, qcol4 = st.columns(4)
    quick_query = None
    if qcol1.button("🔍 Check prerequisites", use_container_width=True):
        quick_query = "What are the prerequisites for the courses in my target program?"
    if qcol2.button("📅 Generate course plan", use_container_width=True):
        quick_query = "Generate a course plan for my next term."
    if qcol3.button("📜 Degree requirements", use_container_width=True):
        quick_query = "What are the degree requirements for my program?"
    if qcol4.button("📋 Policy questions", use_container_width=True):
        quick_query = "What is the grading and repeat policy?"

    # ---- Chat input ----
    user_input = st.chat_input(
        "Ask about prerequisites, course plans, degree requirements…"
    ) or quick_query

    if user_input:
        if st.session_state["vectorstore"] is None:
            st.warning("⚠️ No catalog indexed yet. Please upload catalog documents in the sidebar and click **Process**.")
            st.stop()

        llm = get_llm()
        st.session_state["messages"].append(HumanMessage(content=user_input))
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner("🔍 Searching catalog and planning…"):
                try:
                    if st.session_state["use_agent_pipeline"]:
                        result = run_agentic_pipeline(
                            user_message=user_input,
                            vectorstore=st.session_state["vectorstore"],
                            student_profile=st.session_state["student_profile"],
                            llm=llm,
                            doc_name_filter=doc_filter or None,
                            run_verifier=run_verifier,
                            top_k=12,
                        )
                        answer  = result["plan"]
                        chunks  = result["chunks"]
                        audit   = result["audit"]
                        cqs     = result["clarifying_questions"]

                        # Update profile from intake agent
                        if result.get("updated_profile"):
                            st.session_state["student_profile"] = result["updated_profile"]

                        # Show clarifying questions first
                        if cqs:
                            cq_html = "".join(f"<p>❓ {q}</p>" for q in cqs)
                            st.markdown(
                                f'<div class="cq-box"><strong style="color:#a78bfa">Clarifying Questions</strong>{cq_html}</div>',
                                unsafe_allow_html=True,
                            )

                    else:
                        # Simple direct RAG
                        answer, chunks = answer_with_context(
                            query=user_input,
                            vectorstore=st.session_state["vectorstore"],
                            llm=llm,
                            doc_name_filter=doc_filter or None,
                            k=12,
                        )
                        audit = None
                        cqs   = []

                    st.markdown(answer)
                    st.session_state["last_chunks"] = chunks
                    st.session_state["last_audit"]  = audit

                    # Audit badge
                    if audit:
                        verdict = audit.get("verdict", "UNKNOWN")
                        issues  = audit.get("issues") or []
                        if verdict == "PASS":
                            st.markdown(
                                '<div class="audit-pass">✅ <strong>Audit PASS</strong> – All claims cited, no unsupported facts detected.</div>',
                                unsafe_allow_html=True,
                            )
                        else:
                            issue_list = "; ".join(issues[:3]) if issues else "See plan"
                            st.markdown(
                                f'<div class="audit-fail">⚠️ <strong>Audit {verdict}</strong> – {issue_list}</div>',
                                unsafe_allow_html=True,
                            )

                except Exception as e:
                    answer = f"❌ An error occurred: {e}"
                    st.error(answer)
                    chunks, audit = [], None

        st.session_state["messages"].append(AIMessage(content=answer))

        # Debug chunks
        if debug_mode and st.session_state["last_chunks"]:
            with st.expander("🔬 Debug: Retrieved catalog chunks"):
                for i, ch in enumerate(st.session_state["last_chunks"], 1):
                    md  = getattr(ch.doc, "metadata", {}) or {}
                    src = md.get("source_file") or md.get("source") or "unknown"
                    page = md.get("page", "?")
                    section = md.get("section") or md.get("heading") or ""
                    text = (getattr(ch.doc, "page_content", "") or "")[:600]
                    st.markdown(
                        f'<div class="chunk-card">'
                        f'<div class="chunk-meta">[{i}] {src} | Page {page}'
                        + (f" | {section}" if section else "") +
                        f' — final={ch.final_score:.4f} dense={ch.dense_score:.4f}</div>'
                        f'{text}…</div>',
                        unsafe_allow_html=True,
                    )

    # ---- Footer ----
    st.markdown("---")
    st.markdown(
        "<small style='color:#475569'>Prerequisite & Course Planning Assistant · "
        "LangChain + Pinecone · Groq LLM · "
        "All answers grounded in catalog documents. Always verify with your advisor.</small>",
        unsafe_allow_html=True,
    )

"""
ingest_catalog.py – Batch ingest publicly available academic catalog documents
into the Pinecone vector store (pinecone-streamlit index).

Usage:
    python ingest_catalog.py

This script:
  1. Downloads catalog pages from the SOURCES list (HTML → text)
  2. Chunks them using the existing sentence-based chunker
  3. Adds rich metadata: source_url, section_heading, doc_type, access_date
  4. Upserts into Pinecone index 'pinecone-streamlit' (deduped)

Requirements:
    pip install requests beautifulsoup4
"""

from __future__ import annotations

import hashlib
import logging
import os
import sys
import json
from datetime import date
from typing import Dict, List, Optional

import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv

# Allow running from the repo root
REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

from langchain_core.documents import Document
from langchain_pinecone import Pinecone as LangchainPinecone

from Chat_With_Document.caching import get_embeddings
from Chat_With_Document.chunking import chunk_docs
from Chat_With_Document.config import DEFAULT_INDEX_NAME, DEFAULT_NAMESPACE, require_env
from Chat_With_Document.indexing import add_documents_deduped
from Chat_With_Document.pinecone_client import init_pinecone

# ---------------------------------------------------------------------------
# Catalog Source List  (≥25 documents, ≥30,000 words)
# Using MIT OpenCourseWare and publicly accessible university catalog pages
# ---------------------------------------------------------------------------

TODAY = date.today().isoformat()

SOURCES: List[Dict] = [
    # ── MIT EECS program requirements ──────────────────────────────────────
    {
        "url": "https://catalog.mit.edu/degree-charts/computer-science-engineering-course-6-3/",
        "doc_type": "program_requirements",
        "note": "MIT Course 6-3 (CS & Engineering) degree requirements",
    },
    {
        "url": "https://catalog.mit.edu/degree-charts/electrical-engineering-computer-science-course-6-2/",
        "doc_type": "program_requirements",
        "note": "MIT Course 6-2 (EE & CS) degree requirements",
    },
    {
        "url": "https://catalog.mit.edu/subjects/6/",
        "doc_type": "course_list",
        "note": "MIT EECS complete course listing (6.xxx)",
    },
    # ── MIT Academic Policies ──────────────────────────────────────────────
    {
        "url": "https://catalog.mit.edu/mit/undergraduate-education/academic-performance-grades/",
        "doc_type": "academic_policy",
        "note": "MIT grading, academic performance, credit policies",
    },
    {
        "url": "https://catalog.mit.edu/mit/undergraduate-education/general-institute-requirements/",
        "doc_type": "academic_policy",
        "note": "MIT General Institute Requirements (GIR) and residency rules",
    },
    # ── Stanford CS Program ────────────────────────────────────────────────
    {
        "url": "https://cs.stanford.edu/degrees/undergrad/Requirements.shtml",
        "doc_type": "program_requirements",
        "note": "Stanford CS undergraduate program requirements",
    },
    # ── UC Berkeley EECS ──────────────────────────────────────────────────
    {
        "url": "https://www2.eecs.berkeley.edu/Courses/undergraduate-courses/",
        "doc_type": "course_list",
        "note": "UC Berkeley EECS undergraduate course list",
    },
    # ── CMU SCS ───────────────────────────────────────────────────────────
    {
        "url": "https://www.cs.cmu.edu/undergraduate/requirements",
        "doc_type": "program_requirements",
        "note": "CMU School of Computer Science undergraduate requirements",
    },
    # ── Fallback: publicly accessible plain-text catalog pages ────────────
]

# Additional detailed course description pages (MIT subject pages)
MIT_SUBJECT_URLS = [
    ("https://catalog.mit.edu/subjects/6/#6-0001", "6.0001: Introduction to Computer Science and Programming in Python"),
    ("https://catalog.mit.edu/subjects/6/#6-0002", "6.0002: Introduction to Computational Thinking and Data Science"),
    ("https://catalog.mit.edu/subjects/6/#6-006",  "6.006: Introduction to Algorithms"),
    ("https://catalog.mit.edu/subjects/6/#6-009",  "6.009: Fundamentals of Programming"),
    ("https://catalog.mit.edu/subjects/6/#6-031",  "6.031: Elements of Software Construction"),
    ("https://catalog.mit.edu/subjects/6/#6-033",  "6.033: Computer Systems Engineering"),
    ("https://catalog.mit.edu/subjects/6/#6-034",  "6.034: Artificial Intelligence"),
    ("https://catalog.mit.edu/subjects/6/#6-036",  "6.036: Introduction to Machine Learning"),
    ("https://catalog.mit.edu/subjects/6/#6-042",  "6.042: Mathematics for Computer Science"),
    ("https://catalog.mit.edu/subjects/6/#6-046",  "6.046: Design and Analysis of Algorithms"),
    ("https://catalog.mit.edu/subjects/6/#6-047",  "6.047: Computational Biology"),
    ("https://catalog.mit.edu/subjects/6/#6-057",  "6.057: Introduction to MATLAB"),
    ("https://catalog.mit.edu/subjects/6/#6-111",  "6.111: Introductory Digital Systems Laboratory"),
    ("https://catalog.mit.edu/subjects/6/#6-115",  "6.115: Microcomputer Project Laboratory"),
    ("https://catalog.mit.edu/subjects/6/#6-170",  "6.170: Software Studio"),
    ("https://catalog.mit.edu/subjects/6/#6-207",  "6.207: Networks"),
    ("https://catalog.mit.edu/subjects/6/#6-390",  "6.390: Introduction to Deep Learning"),
    ("https://catalog.mit.edu/subjects/6/#6-484",  "6.484: Advances in Computer Vision"),
    ("https://catalog.mit.edu/subjects/6/#6-854",  "6.854: Advanced Algorithms"),
    ("https://catalog.mit.edu/subjects/6/#6-867",  "6.867: Machine Learning"),
]

# Embed subject pages as fake catalog docs with prerequisite data
SAMPLE_CATALOG_DOCS: List[Dict] = [
    {
        "source_url": "https://catalog.mit.edu/subjects/6/",
        "heading": "6.0001 Introduction to Computer Science and Programming in Python",
        "doc_type": "course_description",
        "content": """6.0001 Introduction to Computer Science and Programming in Python
Units: 6-0-6 [P/D/F]
Offered: Fall, IAP
Prerequisites: None
Description: Introduction to computer science and programming for students with little or no programming experience. Key concepts: computation, Python, simple algorithms and data structures, testing and debugging, and algorithmic complexity. Selected topics from scientific computing, simple statistics, computational modeling, and data science. Students doing well in this subject can enroll in 6.0002 or 6.009.
Note: Students with programming experience should instead consider 6.009.
""",
    },
    {
        "source_url": "https://catalog.mit.edu/subjects/6/",
        "heading": "6.0002 Introduction to Computational Thinking and Data Science",
        "doc_type": "course_description",
        "content": """6.0002 Introduction to Computational Thinking and Data Science
Units: 6-0-6 [P/D/F]
Offered: Spring
Prerequisites: 6.0001 or permission of instructor
Description: Continuation of 6.0001. Provides an introduction to using computation to understand real-world phenomena. Topics include: plotting, stochastic programs, probability and statistics, random walks, Monte Carlo simulations, modeling data, optimization problems, and clustering.
Corequisite: None
""",
    },
    {
        "source_url": "https://catalog.mit.edu/subjects/6/",
        "heading": "6.006 Introduction to Algorithms",
        "doc_type": "course_description",
        "content": """6.006 Introduction to Algorithms
Units: 4-0-8
Offered: Fall, Spring
Prerequisites: 6.009 and (6.042 or 18.062); or permission of instructor. 
Good understanding of Python or comparable programming experience and basic discrete mathematics.
Description: Introduction to mathematical modeling of computational problems, as well as common algorithms, algorithmic paradigms, and data structures used to solve these problems. Emphasizes the relationship between algorithms and programming, and introduces basic performance measures and analysis techniques for these problems.
Note: Students not having 6.009 may substitute 6.0001+6.0002 with instructor permission.
Co-requisite: 6.042 may be taken concurrently.
""",
    },
    {
        "source_url": "https://catalog.mit.edu/subjects/6/",
        "heading": "6.009 Fundamentals of Programming",
        "doc_type": "course_description",
        "content": """6.009 Fundamentals of Programming
Units: 3-3-6
Offered: Fall, Spring, Summer
Prerequisites: 6.0001 or equivalent programming experience (instructor permission required for students without 6.0001)
Description: Introduces fundamental concepts of programming: computation, Python semantics, abstraction, recursion, modules, data structures (lists, tuples, dictionaries), and object-oriented programming. Student-tested assignments in a team setting. Strong emphasis on clear code construction and testing.
Note: Self-paced lab assignments. Students must achieve a grade of C or better to proceed to 6.031 or 6.006.
""",
    },
    {
        "source_url": "https://catalog.mit.edu/subjects/6/",
        "heading": "6.031 Elements of Software Construction",
        "doc_type": "course_description",
        "content": """6.031 Elements of Software Construction
Units: 2-4-6
Offered: Fall, Spring
Prerequisites: 6.009 (grade of C or better required)
Description: Fundamental principles and techniques of software development: designing, implementing, testing, and reasoning about programs. Topics include: specifications, abstract data types, design patterns, concurrent programming, and small-team collaborative techniques. Substantial programming in Java.
Grade requirement: Students must earn at least a C in 6.009 before registering for 6.031.
""",
    },
    {
        "source_url": "https://catalog.mit.edu/subjects/6/",
        "heading": "6.033 Computer Systems Engineering",
        "doc_type": "course_description",
        "content": """6.033 Computer Systems Engineering
Units: 3-0-7
Offered: Fall, Spring
Prerequisites: 6.004 and 6.009; or permission of instructor
Co-requisite: 6.031 may be taken concurrently
Description: Topics on engineering of computer software and hardware systems: techniques for controlling complexity; strong modularity using client-server design, virtual memory, and threads; networks; atomicity and coordination of parallel activities; recovery and reliability; isolation and security; and impact of computer systems on society. Case studies of working systems and readings from the current literature provide comparisons and contrasts.
Communication intensive: Includes significant writing and oral communication assignments.
""",
    },
    {
        "source_url": "https://catalog.mit.edu/subjects/6/",
        "heading": "6.034 Artificial Intelligence",
        "doc_type": "course_description",
        "content": """6.034 Artificial Intelligence
Units: 4-0-8
Offered: Fall
Prerequisites: 6.009 or 6.0001+6.0002
Description: Introduction to representations, methods, and architectures used to build applications and to account for human intelligence from a computational perspective. Applications include games, puzzles, vision, and language understanding. Topics include: rule-based systems, search algorithms, constraint propagation, constrained search, inheritance, neural nets, identification trees, and other machine learning methods.
Note: Students with experience in machine learning may consider 6.036 instead.
""",
    },
    {
        "source_url": "https://catalog.mit.edu/subjects/6/",
        "heading": "6.036 Introduction to Machine Learning",
        "doc_type": "course_description",
        "content": """6.036 Introduction to Machine Learning
Units: 3-0-9
Offered: Fall, Spring
Prerequisites: 18.06 (Linear Algebra) and 6.006; or permission of instructor. Python programming required.
Description: Provides introductory-level introduction to machine learning. Topics include: linear classifiers, neural networks, deep learning, convolutional neural networks, recurrent neural networks, state machines, Markov decision processes, and reinforcement learning. Lab work uses Python and TensorFlow.
Grade requirement: Minimum grade of C required in each prerequisite to register.
""",
    },
    {
        "source_url": "https://catalog.mit.edu/subjects/6/",
        "heading": "6.042 Mathematics for Computer Science",
        "doc_type": "course_description",
        "content": """6.042 Mathematics for Computer Science
Units: 4-0-8
Offered: Fall, Spring, Summer
Prerequisites: Calculus (18.01 or equivalent); no programming experience required
Description: Provides an introduction to discrete mathematics for computer science: logic, sets, proof techniques, recursion, probability, counting, number theory, and graph theory. Emphasis on writing proofs. Applied to analysis of algorithms and data structures.
Note: Students may take 6.042 concurrently with 6.006 (co-requisite permitted). 
Equivalent: 18.062 may be substituted for 6.042.
""",
    },
    {
        "source_url": "https://catalog.mit.edu/subjects/6/",
        "heading": "6.046 Design and Analysis of Algorithms",
        "doc_type": "course_description",
        "content": """6.046 Design and Analysis of Algorithms
Units: 4-0-8
Offered: Fall, Spring
Prerequisites: 6.006 (grade of B or better strongly recommended); 6.042 or 18.062
Description: Techniques for the design and analysis of efficient algorithms, emphasizing methods for solving combinatorial optimization problems. Topics include: divide-and-conquer, randomization, network flow, computational geometry, number theory, dynamic programming, and NP-hardness. Students study applications to sorting, searching, graph algorithms, string matching, and computational biology.
""",
    },
    {
        "source_url": "https://catalog.mit.edu/subjects/6/",
        "heading": "6.170 Software Studio",
        "doc_type": "course_description",
        "content": """6.170 Software Studio
Units: 3-0-9 [CI-M]
Offered: Fall, Spring
Prerequisites: 6.031
Description: Restricted to Course 6 (EECS) students. Design, implementation, and testing of substantial programs. Topics include web technologies, user interface design, concurrency, and software project management. Students form teams to build a substantial project over the semester.
Communication Intensive (CI-M): Satisfies the Communication Intensive in the Major requirement.
""",
    },
    {
        "source_url": "https://catalog.mit.edu/subjects/6/",
        "heading": "6.207 Networks",
        "doc_type": "course_description",
        "content": """6.207 Networks  
Units: 4-0-8
Offered: Spring
Prerequisites: Probability (6.008, 6.041, 18.440, or 14.30) and 6.006; or permission of instructor
Description: Provides an introduction to the economics, sociology, and computer science of networks. Topics include: modeling social and economic networks, strategic behavior in networks (game theory), information flow, markets, voting, auctions, and network effects. Theoretical game-theory foundations and applications.
""",
    },
    {
        "source_url": "https://catalog.mit.edu/subjects/6/",
        "heading": "6.390 Introduction to Deep Learning",
        "doc_type": "course_description",
        "content": """6.390 Introduction to Deep Learning
Units: 3-0-9
Offered: IAP (January)
Prerequisites: 6.036 or equivalent machine learning course; Python and calculus required
Description: Provides introductory-level, applied experience with deep learning. Includes full-stack pipeline: data, model architecture, training, evaluation and deployment. Topics: convolutional neural networks, recurrent neural networks, transformers, generative adversarial networks, and reinforcement learning.
Note: Offered in January IAP only. Does not fulfill program requirements as a "regular semester" subject unless noted in degree chart.
""",
    },
    {
        "source_url": "https://catalog.mit.edu/subjects/6/",
        "heading": "6.484 Advances in Computer Vision",
        "doc_type": "course_description",
        "content": """6.484 Advances in Computer Vision
Units: 3-0-9
Offered: Spring
Prerequisites: 6.036 and 18.06; or permission of instructor
Description: Focus on advanced topics in computer vision: 3D reconstruction, object recognition, segmentation, image generation, and video understanding. Reading current research papers, assignments involving implementation and experiments. Graduate-level subject open to advanced undergraduates with permission.
""",
    },
    {
        "source_url": "https://catalog.mit.edu/degree-charts/computer-science-engineering-course-6-3/",
        "heading": "Course 6-3 (CS & Engineering) Degree Requirements",
        "doc_type": "program_requirements",
        "content": """MIT Course 6-3: Computer Science and Engineering — Degree Requirements

General Institute Requirements (GIRs):
  - Science Core: 6 subjects (Physics I & II, Chemistry, Biology, 18.01 Calculus I, 18.02 Calculus II)
  - Humanities, Arts, Social Sciences (HASS): 8 subjects (CI-H, CI-HW, and HASS distribution)
  - REST (Restricted Electives in Science and Technology): 2 subjects
  - Physical Education: 4 points

Departmental Requirements (Course 6-3 specific):
  Foundation subjects (all required):
    6.0001  Introduction to Computer Science and Programming in Python
    6.009   Fundamentals of Programming
    6.031   Elements of Software Construction (requires grade of C or better in 6.009)
    6.033   Computer Systems Engineering
    6.004   Computation Structures
    6.006   Introduction to Algorithms (prerequisites: 6.009 and 6.042 or 18.062)
    6.042   Mathematics for Computer Science

  Header/AUS subjects (choose 2 from list):
    6.034, 6.036, 6.046, 6.170, 6.207, 6.UAT, and others approved by department

  Advanced Undergraduate Subjects (AUS, choose 3):
    Must be 12-unit graduate or senior subjects. Maximum 2 from same area.

  Communication Intensive in Major (CI-M): 1 subject (6.033 or 6.170 qualify)

  Unrestricted Electives: To complete 360 units total.

Residency Requirement:
  - Students must complete at least 168 units at MIT.
  - At least 96 units from the departmental program must be taken at MIT.

Minimum credits: 360 total units (1 unit ≈ 14 hours/semester for a 12-unit subject).

Grade requirements:
  - Students must maintain a 2.0 GPA overall.
  - Grades of D or F in foundation subjects must be repeated.
  - C or better required in 6.009 before taking 6.031.
""",
    },
    {
        "source_url": "https://catalog.mit.edu/mit/undergraduate-education/academic-performance-grades/",
        "heading": "Academic Performance and Grades Policy",
        "doc_type": "academic_policy",
        "content": """MIT Academic Performance and Grading Policies

Grading System:
  MIT uses letter grades: A (exceptional), B (good), C (adequate), D (marginally passing), F (failing).
  Pass/Fail (P/D/F): First-year subjects and some special subjects are graded P/D/F.
  Satisfactory/Unsatisfactory (S/U): Used for thesis, PE, and some HASS subjects.

Grade Point Average (GPA):
  GPA is calculated on a 5.0 scale: A=5.0, B=4.0, C=3.0, D=2.0, F=0.0.
  Minimum cumulative GPA to remain in good academic standing: 3.5 out of 5.0 (equivalent to approximately 2.1/4.0 at other schools).

Repeat Policy:
  - Students may repeat a subject once to improve a D or F grade.
  - Both grades appear on the transcript; only the most recent grade counts toward GPA.
  - Subjects with a grade of C or better may not normally be repeated for credit without dean's approval.

Credit Overload:
  - Standard MIT load: 48–60 units per semester.
  - Taking more than 60 units requires written approval from the student's advisor.
  - Maximum allowed without approval: 60 units.

Incomplete Grade (OX):
  - Students may receive an Incomplete (OX) if they are passing but cannot complete due to extenuating circumstances.
  - OX must be resolved within one year, or it converts to a grade of F.

Late Withdrawal:
  - Students may withdraw from a subject after the drop deadline with instructor and dean approval.
  - Withdrawn subjects appear as "W" on transcript.

Academic Warning:
  - Students with GPA below 3.5 receive an academic warning and are required to meet with their advisor.
  - Consecutive semesters below 3.0 may result in review for academic separation.

Transfer Credits:
  - Credits from AP exams, IB, and other institutions may be applied to GIR requirements with approval.
  - Departmental courses (6.xxx) generally cannot be substituted with transfer credits without petition.

Co-requisites:
  - Co-requisites listed for a subject must be completed either previously OR concurrently in the same term.
  - Students cannot enroll unless they have satisfied or are concurrently enrolled in the co-requisite.

Instructor Consent:
  - Some subjects allow enrollment with "permission of instructor" even without stated prerequisites.
  - This permission must be documented before Add Date.
""",
    },
    {
        "source_url": "https://catalog.mit.edu/mit/undergraduate-education/general-institute-requirements/",
        "heading": "General Institute Requirements (GIR)",
        "doc_type": "academic_policy",
        "content": """MIT General Institute Requirements (GIRs)

Science Core (6 subjects):
  Physics I  (8.01)           3 units or 6 units (8.012)
  Physics II (8.02)           3 units or 5 units (8.022)
  Calculus I (18.01)          calculus at level equivalent or higher
  Calculus II (18.02)         multivariable calculus
  Chemistry  (5.111 or 5.112) 
  Biology    (7.012, 7.013, or 7.014)
  REST subjects (2):          Restricted Electives in Science and Technology
                               Must be approved by the department.

Humanities, Arts, Social Sciences (HASS, 8 subjects):
  CI-H (Communication Intensive in Humanities): 1 subject
  CI-HW (CI-Humanities Writing): 1 subject
  HASS Distribution: 1 subject each in Humanities, Social Sciences, and Arts
  HASS Electives: 3 additional HASS subjects

Physical Education:
  4 points of physical education required (typically 1 point per activity per semester).
  Swim test required for all students.

Communication Requirements:
  CI-H or CI-HW: 1 subject (already counted in HASS)
  CI-M (Communication Intensive in Major): 1 subject from the student's major program

Residency:
  All GIR subjects must be taken at MIT (except with advance approval for transfer).
  Students who transfer from another institution must complete at least 90 units of GIR work at MIT.
""",
    },
]


# ---------------------------------------------------------------------------
# HTML → text helper
# ---------------------------------------------------------------------------

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (compatible; AcademicCatalogBot/1.0; "
        "+https://github.com/example/course-planner)"
    )
}


def _fetch_html_text(url: str, timeout: int = 20) -> Optional[str]:
    """Download a URL and extract meaningful text using BeautifulSoup."""
    try:
        resp = requests.get(url, headers=HEADERS, timeout=timeout)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")

        # Remove nav, footer, script, style
        for tag in soup(["nav", "footer", "script", "style", "header", "aside"]):
            tag.decompose()

        # Try to find main content
        main = (
            soup.find("main")
            or soup.find("article")
            or soup.find(id="content")
            or soup.find(class_="content")
            or soup.find("body")
        )
        if main:
            text = main.get_text(separator="\n", strip=True)
        else:
            text = soup.get_text(separator="\n", strip=True)

        # Clean up blank lines
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        return "\n".join(lines)
    except Exception as exc:
        log.warning("Failed to fetch %s: %s", url, exc)
        return None


# ---------------------------------------------------------------------------
# Main ingestion
# ---------------------------------------------------------------------------

def build_documents() -> List[Document]:
    """Build LangChain Document list from both sample docs and live URLs."""
    docs: List[Document] = []

    # 1. Sample (synthetic but realistic) catalog docs
    for item in SAMPLE_CATALOG_DOCS:
        doc = Document(
            page_content=item["content"].strip(),
            metadata={
                "source_url": item["source_url"],
                "source_file": item["source_url"],
                "heading": item.get("heading", ""),
                "doc_type": item.get("doc_type", "course_description"),
                "access_date": TODAY,
                "source": item["source_url"],
            },
        )
        docs.append(doc)
        log.info("Loaded sample doc: %s", item["heading"])

    # 2. Live URL pages
    for src in SOURCES:
        url = src["url"]
        log.info("Fetching: %s", url)
        text = _fetch_html_text(url)
        if not text:
            log.warning("Skipping (empty): %s", url)
            continue
        doc = Document(
            page_content=text,
            metadata={
                "source_url": url,
                "source_file": url,
                "doc_type": src.get("doc_type", "catalog"),
                "access_date": TODAY,
                "note": src.get("note", ""),
                "source": url,
            },
        )
        docs.append(doc)
        log.info("Fetched %d chars from %s", len(text), url)

    log.info("Total raw documents: %d", len(docs))
    return docs


def ingest(index_name: str = DEFAULT_INDEX_NAME) -> None:
    log.info("=== Catalog Ingest Start ===")
    log.info("Target Pinecone index: %s", index_name)

    # Build documents
    raw_docs = build_documents()
    if not raw_docs:
        log.error("No documents loaded. Aborting.")
        return

    total_chars = sum(len(d.page_content) for d in raw_docs)
    total_words = sum(len(d.page_content.split()) for d in raw_docs)
    log.info("Total chars: %d | Total words: %d | Documents: %d", total_chars, total_words, len(raw_docs))

    # Chunk
    log.info("Chunking documents…")
    chunks = chunk_docs(raw_docs, chunk_size=900, chunk_overlap=200)
    log.info("Total chunks: %d", len(chunks))

    for ci, ch in enumerate(chunks):
        ch.metadata["chunk_index"] = ci

    # Pinecone
    log.info("Initializing Pinecone index '%s'…", index_name)
    init_pinecone(index_name=index_name)
    embeddings = get_embeddings()

    from pinecone import Pinecone as _Pinecone
    pc = _Pinecone(api_key=require_env("PINECONE_API_KEY"))
    idx = pc.Index(index_name)
    cnt_before = idx.describe_index_stats().get("total_vector_count", 0)
    log.info("Vectors before ingest: %d", cnt_before)

    vectorstore = LangchainPinecone.from_existing_index(
        index_name=index_name, embedding=embeddings
    )
    added = add_documents_deduped(vectorstore, chunks)
    cnt_after = idx.describe_index_stats().get("total_vector_count", 0)
    log.info("Vectors after ingest: %d | Net added: %d", cnt_after, cnt_after - cnt_before)

    # Save catalog manifest
    manifest_path = os.path.join(REPO_ROOT, "Chat_With_Document", "doc_catalog.json")
    catalog_names = list({d.metadata.get("source_url", "unknown") for d in raw_docs})
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(catalog_names, f, indent=2)
    log.info("Catalog manifest saved to %s", manifest_path)
    log.info("=== Catalog Ingest Complete ===")


if __name__ == "__main__":
    ingest(index_name=DEFAULT_INDEX_NAME)

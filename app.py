"""
Research Agent X
A multi-agent research assistant: Planner → (You) → Researcher → Analyst → Writer → Critic ↺
Built with LangGraph + Streamlit + Groq.
"""
import json
import operator
import os
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from html import escape
from typing import Annotated, Literal, TypedDict

import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

st.set_page_config(page_title="Research Agent X", page_icon="🔎", layout="wide")
load_dotenv()


# =====================================================================
# 0. SETTINGS
# =====================================================================
def get_secret(name, default=None):
    """Read a value from Streamlit Secrets, else from environment / .env."""
    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return os.getenv(name, default)


GROQ_API_KEY = get_secret("GROQ_API_KEY")
MAX_REVISIONS = int(get_secret("MAX_REVISIONS", "2"))
PREFERRED_MODELS = ["openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b"]
NOT_CHAT_MODELS = ("whisper", "orpheus", "guard", "tts", "compound")
MAX_SOURCES = 12          # sources sent to the LLM (keeps prompts small for the free tier)
CHARS_PER_SOURCE = 700
EMBED_MODEL = "BAAI/bge-small-en-v1.5"   # embedding model for PDF vector search
MIN_SIMILARITY = 0.5                     # ignore PDF chunks less similar than this (bge scale)
TODAY = date.today().strftime("%B %Y")   # e.g. "December 2026": tells agents what "latest" means


def clean_citations(text):
    """Some models write citations as 【3】 or 【3†source】. Convert them all to [3]."""
    return re.sub(r"【\s*(\d+)[^】]*】", r"[\1]", text or "")

MODEL = PREFERRED_MODELS[0]   # replaced by the sidebar choice


@st.cache_data(ttl=3600, show_spinner=False)
def list_chat_models(api_key):
    """Ask Groq which models exist right now, so a retired model never breaks the app."""
    try:
        from groq import Groq
        ids = [m.id for m in Groq(api_key=api_key).models.list().data]
        ids = [i for i in ids if not any(w in i.lower() for w in NOT_CHAT_MODELS)]
    except Exception:
        ids = []
    ordered = [m for m in PREFERRED_MODELS if m in ids] + sorted(m for m in ids if m not in PREFERRED_MODELS)
    return ordered or PREFERRED_MODELS


# =====================================================================
# 1. SHARED STATE: the "memory" every agent reads and writes
# =====================================================================
class ResearchState(TypedDict, total=False):
    question: str
    plan: list[str]
    doc_chunks: list[dict]
    sources: list[dict]
    analysis: str
    chart: dict | None
    report: str
    critique: dict
    feedback: str
    revisions: int
    trace: Annotated[list[dict], operator.add]   # each agent appends its own log line


# =====================================================================
# 2. STRUCTURED OUTPUTS: the exact "forms" agents must fill in
# =====================================================================
class Plan(BaseModel):
    sub_questions: list[str] = Field(description="3-5 short, specific web search queries")


class ChartSpec(BaseModel):
    title: str
    labels: list[str]
    values: list[float]
    unit: str = Field(default="", description="e.g. '%', 'units', 'INR crore'")


class Analysis(BaseModel):
    findings: str = Field(description="Markdown bullet points, each ending with citations like [1] or [2][4]")
    chart: ChartSpec | None = Field(default=None, description="Only if sources give 3-8 comparable numbers. Never invent numbers.")


class Critique(BaseModel):
    score: int = Field(description="Quality score from 1 to 10")
    verdict: Literal["approve", "revise", "research_more"]
    issues: list[str] = Field(default_factory=list, description="Specific problems found")
    new_queries: list[str] = Field(default_factory=list, description="1-3 new web searches, only for research_more")


# =====================================================================
# 3. LLM HELPERS
# =====================================================================
def get_llm(temp=0.2):
    return ChatGroq(model=MODEL, temperature=temp, max_retries=2, api_key=GROQ_API_KEY)


def _tokens(msg):
    usage = getattr(msg, "usage_metadata", None) or {}
    return usage.get("total_tokens", 0)


def _extract_json(text):
    """Pull the first {...} block out of a reply (models sometimes wrap JSON in text or ```)."""
    match = re.search(r"\{.*\}", text or "", re.S)
    if not match:
        raise ValueError("no JSON object found in the reply")
    return match.group(0)


def ask_structured(schema, prompt, temp=0.2):
    """Get a validated Pydantic object from the LLM. Returns (obj, tokens, seconds).

    Strategy 1: tool calling (with_structured_output).
    Strategy 2 (fallback): ask for plain JSON and validate it ourselves, retrying once
    with the validation error. Needed because some models answer in prose instead.
    """
    start, tokens = time.perf_counter(), 0
    try:
        out = get_llm(temp).with_structured_output(schema, include_raw=True).invoke(prompt)
        tokens += _tokens(out.get("raw"))
        if out.get("parsed") is not None:
            return out["parsed"], tokens, time.perf_counter() - start
    except Exception as e:
        if "429" in str(e) or "rate limit" in str(e).lower():
            raise

    json_prompt = (f"{prompt}\n\nReply with ONLY one valid JSON object, no markdown and no extra text, "
                   f"matching this JSON schema:\n{json.dumps(schema.model_json_schema())}")
    last_error = None
    for _ in range(2):
        msg = get_llm(temp).invoke(json_prompt)
        tokens += _tokens(msg)
        try:
            return schema.model_validate_json(_extract_json(msg.content)), tokens, time.perf_counter() - start
        except Exception as e:
            last_error = e
            json_prompt += f"\n\nYour previous reply was invalid ({e}). Return ONLY the corrected JSON."
    raise ValueError(f"Could not get a valid {schema.__name__} from the model: {last_error}")


def ask_text(prompt, temp=0.3):
    start = time.perf_counter()
    msg = get_llm(temp).invoke(prompt)
    return msg.content, _tokens(msg), time.perf_counter() - start


def log(agent, summary, tokens=0, secs=0.0):
    return [{"agent": agent, "summary": summary, "tokens": tokens, "seconds": round(secs, 2)}]


def format_sources(sources):
    return "\n\n".join(
        f"[{s['id']}] {s['title']} ({s['url']})\n{s['content'][:CHARS_PER_SOURCE]}"
        for s in sources[:MAX_SOURCES]
    )


# =====================================================================
# 4. TOOLS: web search + your own PDFs
# =====================================================================
def web_search(query, k=4):
    try:
        from ddgs import DDGS
        with DDGS() as d:
            results = d.text(query, max_results=k) or []
        return [{"title": r.get("title", ""), "url": r.get("href", ""), "content": r.get("body", "")}
                for r in results]
    except Exception as e:
        print(f"Search failed for '{query}': {e}")
        return []


# ---------- Vector RAG over your PDFs: chunk → embed → FAISS → semantic search ----------
@st.cache_resource(show_spinner="Loading embedding model (first time only)...")
def get_embedder():
    """Small, fast embedding model (384 dims). Runs on CPU, no API key needed."""
    from fastembed import TextEmbedding
    return TextEmbedding(EMBED_MODEL)


def embed(texts, is_query=False):
    """Turn texts into normalised vectors (so inner product = cosine similarity)."""
    model = get_embedder()
    vecs = model.query_embed(texts) if is_query else model.embed(texts)
    arr = np.array(list(vecs), dtype="float32")
    return arr / (np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12)


def pdf_to_chunks(files, size=800, overlap=150):
    """Read PDFs and split into overlapping chunks, then embed every chunk."""
    from pypdf import PdfReader
    chunks = []
    for f in files:
        for page_no, page in enumerate(PdfReader(f).pages, 1):
            text = re.sub(r"\s+", " ", page.extract_text() or "").strip()
            for part, i in enumerate(range(0, len(text), size - overlap)):
                piece = text[i:i + size]
                if len(piece) > 50:
                    chunks.append({"title": f"{f.name} (page {page_no})",
                                   "url": f"pdf://{f.name}#page={page_no}&part={part}",
                                   "content": piece})
    if chunks:
        vectors = embed([c["content"] for c in chunks])
        for c, v in zip(chunks, vectors):
            c["vec"] = v.tolist()
    return chunks


def vector_search(queries, chunks, k=3):
    """Semantic search with FAISS: for each query, return the top-k most similar PDF chunks."""
    if not chunks or not queries:
        return [[] for _ in queries]
    import faiss
    matrix = np.array([c["vec"] for c in chunks], dtype="float32")
    index = faiss.IndexFlatIP(matrix.shape[1])        # inner product on normalised vectors = cosine
    index.add(matrix)
    scores, ids = index.search(embed(queries, is_query=True), min(k, len(chunks)))
    results = []
    for row_scores, row_ids in zip(scores, ids):
        hits = []
        for score, idx in zip(row_scores, row_ids):
            if idx >= 0 and score >= MIN_SIMILARITY:
                hit = {key: val for key, val in chunks[idx].items() if key != "vec"}
                hits.append({**hit, "score": round(float(score), 3)})
        results.append(hits)
    return results


# =====================================================================
# 5. THE AGENTS
# =====================================================================
def planner(state):
    plan, tok, s = ask_structured(Plan, f"""You are a research planner. Today is {TODAY}.
Break the question into 3-5 short web search queries covering different angles
(facts, numbers, recent news, comparisons).
Focus on the LATEST information: add the current year or words like "latest" to queries
where recency matters, so old articles are not returned.

Question: {state['question']}""")
    subs = [q.strip() for q in plan.sub_questions if q.strip()][:5] or [state["question"]]
    return {"plan": subs, "sources": [], "revisions": 0, "feedback": "", "critique": {},
            "trace": log("🧭 Planner", f"made {len(subs)} sub-questions", tok, s)}


def researcher(state):
    critique = state.get("critique") or {}
    queries = critique.get("new_queries") if critique.get("verdict") == "research_more" else state["plan"]
    sources = list(state.get("sources", []))
    seen = {s["url"] for s in sources}
    start = time.perf_counter()

    doc_hits = vector_search(queries, state.get("doc_chunks", []))   # 📄 semantic search in your PDFs
    with ThreadPoolExecutor(max_workers=3) as pool:                   # ⚡ web searches run in parallel
        web_results = list(pool.map(web_search, queries))

    pdf_count = 0
    for q, pdf_results, results in zip(queries, doc_hits, web_results):
        pdf_count += len(pdf_results)
        for r in pdf_results + results:                                # PDFs first: your data wins
            if r["url"] and r["url"] not in seen:
                seen.add(r["url"])
                sources.append({"id": len(sources) + 1, "query": q, **r})

    return {"sources": sources,
            "trace": log("🌐 Researcher",
                         f"{len(queries)} queries → {pdf_count} PDF chunks + web → {len(sources)} sources",
                         0, time.perf_counter() - start)}


def analyst(state):
    if not state.get("sources"):
        return {"analysis": "_No sources found. Try again or rephrase the question._", "chart": None,
                "trace": log("📊 Analyst", "no sources to analyse")}
    a, tok, s = ask_structured(Analysis, f"""You are a data analyst. Using ONLY the sources below,
list the key findings as markdown bullet points, each ending with citations like [2].
Prefer numbers, dates and names. Mention where sources disagree.
Add a chart only if the sources contain real comparable numbers.

Question: {state['question']}

Sources:
{format_sources(state['sources'])}""")
    chart = None
    if a.chart and 0 < len(a.chart.labels) == len(a.chart.values):
        chart = a.chart.model_dump()
    return {"analysis": clean_citations(a.findings), "chart": chart,
            "trace": log("📊 Analyst", "findings ready" + (" + chart" if chart else ""), tok, s)}


def writer(state):
    fix = ""
    if state.get("feedback"):
        fix = (f"\n\nA reviewer rejected your last draft. Fix these issues:\n{state['feedback']}"
               f"\n\nLast draft:\n{state.get('report', '')}")
    report, tok, s = ask_text(f"""You are a senior research writer. Today is {TODAY}.
If a source describes something as "upcoming" or "expected" but its date has already passed, say the information may be outdated.
Cite sources ONLY in the format [2], never 【2】.
Write a markdown report with these sections:
## Summary
## Key Findings
## Details (use a table if it helps)
## Conclusion
Every factual claim must cite a source like [2]. Use only the material below. Do not add a reference list.

Question: {state['question']}

Analyst findings:
{state['analysis']}

Sources:
{format_sources(state['sources'])}{fix}""")
    return {"report": clean_citations(report),
            "trace": log("✍️ Writer", "revised draft" if fix else "first draft", tok, s)}


def critic(state):
    try:
        c, tok, s = ask_structured(Critique, f"""You are a strict fact-checker. Today is {TODAY}.
Compare the report with the sources. Also flag OUTDATED information (e.g. a "2024-2025 launch" that is now in the past)
and use research_more with newer queries if the sources are old.
Check: 1) is every claim supported by the cited source? 2) does it fully answer the question? 3) are citations present?
Choose verdict:
- "approve" if score >= 8 and there are no unsupported claims
- "research_more" if important information is missing from the sources (give 1-3 new_queries)
- "revise" if the sources are enough but the report has errors

Question: {state['question']}

Report:
{state['report']}

Sources:
{format_sources(state['sources'])}""", temp=0)
    except Exception as e:
        if "429" in str(e) or "rate limit" in str(e).lower():
            raise
        # The critic should never crash the whole run: keep the report and flag it.
        return {"critique": {"score": 0, "verdict": "approve", "issues": [f"Critic unavailable: {e}"], "new_queries": []},
                "feedback": "", "revisions": state.get("revisions", 0) + 1,
                "trace": log("🧐 Critic", "skipped (model error), report kept as is")}

    score = max(1, min(10, c.score))
    return {"critique": {**c.model_dump(), "score": score},
            "feedback": "\n".join(f"- {i}" for i in c.issues),
            "revisions": state.get("revisions", 0) + 1,
            "trace": log("🧐 Critic", f"score {score}/10 → {c.verdict}", tok, s)}


# =====================================================================
# 6. CONNECT THE AGENTS (LangGraph)
# =====================================================================
def route_after_critic(state):
    critique = state["critique"]
    if critique["verdict"] == "approve" or state["revisions"] >= MAX_REVISIONS:
        return "end"
    if critique["verdict"] == "research_more" and critique.get("new_queries"):
        return "researcher"
    return "writer"


def build_graph(human_in_loop=True):
    g = StateGraph(ResearchState)
    g.add_node("planner", planner)
    g.add_node("human_review", lambda state: {})   # pause point: you approve the plan here
    g.add_node("researcher", researcher)
    g.add_node("analyst", analyst)
    g.add_node("writer", writer)
    g.add_node("critic", critic)

    g.add_edge(START, "planner")
    g.add_edge("planner", "human_review")
    g.add_edge("human_review", "researcher")
    g.add_edge("researcher", "analyst")
    g.add_edge("analyst", "writer")
    g.add_edge("writer", "critic")
    g.add_conditional_edges("critic", route_after_critic,
                            {"end": END, "researcher": "researcher", "writer": "writer"})
    return g.compile(checkpointer=MemorySaver(),
                     interrupt_before=["human_review"] if human_in_loop else None)


# =====================================================================
# 7. STREAMLIT UI
# =====================================================================
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap');

:root {
  --ink: #0f172a; --muted: #64748b; --line: #e2e8f0; --card: #ffffff; --soft: #f8fafc; --bg: #f4f6fb;
  --brand: #4f46e5; --brand2: #7c3aed; --ok: #059669;
  --nav: #0b1120; --nav2: #111a2e; --nav-line: #1f2a44; --nav-text: #e2e8f0; --nav-muted: #8b9ab8;
}

/* ============ base: fixed light dashboard (works even if Streamlit is in dark mode) ============ */
html, body, .stApp, [class*="css"] { font-family: 'Plus Jakarta Sans', sans-serif; }
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] { background: var(--bg) !important; }
[data-testid="stMain"] { color: var(--ink); }
[data-testid="stMain"] p, [data-testid="stMain"] li, [data-testid="stMain"] h1, [data-testid="stMain"] h2,
[data-testid="stMain"] h3, [data-testid="stMain"] label, [data-testid="stMain"] td, [data-testid="stMain"] th { color: var(--ink); }
[data-testid="stMain"] [data-testid="stCaptionContainer"] p { color: var(--muted); }
[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 1.4rem; max-width: 1240px; }
#MainMenu, footer, [data-testid="stToolbar"] { visibility: hidden; }

/* inputs in the main area */
[data-testid="stMain"] input, [data-testid="stMain"] textarea {
  background: #fff !important; color: var(--ink) !important; border-radius: 10px !important; }
[data-testid="stMain"] [data-testid="stTextInputRootElement"], [data-testid="stMain"] [data-baseweb="textarea"] {
  background: #fff !important; border: 1px solid var(--line) !important; border-radius: 10px !important; }
[data-testid="stMain"] [data-testid="stForm"] { background: var(--card); border: 1px solid var(--line); border-radius: 18px;
  padding: 20px 22px; box-shadow: 0 1px 3px rgba(15,23,42,.05); }
[data-testid="stMain"] [data-testid="stVerticalBlockBorderWrapper"] { background: var(--card); border-color: var(--line) !important;
  border-radius: 16px !important; }
[data-testid="stMain"] [data-testid="stExpander"], [data-testid="stMain"] [data-testid="stStatusWidget"] { background: var(--card); }

/* ============ sidebar: professional dark navy panel ============ */
section[data-testid="stSidebar"] { background: linear-gradient(180deg, var(--nav) 0%, var(--nav2) 100%) !important;
  border-right: 1px solid var(--nav-line); }
section[data-testid="stSidebar"] * { color: var(--nav-text); }
section[data-testid="stSidebar"] label, section[data-testid="stSidebar"] label p { color: var(--nav-text) !important;
  font-weight: 600; font-size: .85rem; }
section[data-testid="stSidebar"] [data-testid="stSelectbox"] > div > div { background-color: var(--nav2) !important;
  border: 1px solid #334155 !important; border-radius: 10px !important; }
section[data-testid="stSidebar"] [data-testid="stSelectbox"] input { color: var(--nav-text) !important;
  -webkit-text-fill-color: var(--nav-text) !important; opacity: 1 !important; }
section[data-testid="stSidebar"] [data-testid="stSelectbox"] svg { fill: var(--nav-muted) !important; color: var(--nav-muted) !important; }
section[data-testid="stSidebar"] [data-testid="stTooltipIcon"] * { color: var(--nav-muted) !important; stroke: var(--nav-muted) !important; }
section[data-testid="stSidebar"] [data-baseweb="select"] svg { fill: var(--nav-muted); }
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] { background: rgba(255,255,255,.03) !important;
  border: 1.5px dashed #334155 !important; border-radius: 12px !important; }
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button { background: var(--nav2) !important;
  border: 1px solid #334155 !important; color: var(--nav-text) !important; }
section[data-testid="stSidebar"] small, section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzoneInstructions"] span {
  color: var(--nav-muted) !important; }
section[data-testid="stSidebar"] hr { border-color: var(--nav-line) !important; margin: 14px 0; }
section[data-testid="stSidebar"] div.stButton > button { background: rgba(255,255,255,.06) !important;
  border: 1px solid #334155 !important; color: var(--nav-text) !important; border-radius: 10px; }
section[data-testid="stSidebar"] div.stButton > button:hover { border-color: var(--brand) !important; background: rgba(79,70,229,.18) !important; }
section[data-testid="stSidebar"] [data-testid="stTooltipIcon"] svg { stroke: var(--nav-muted); }

.brand { display: flex; align-items: center; gap: 12px; padding: 4px 0 6px 0; }
.logo { width: 42px; height: 42px; border-radius: 12px; flex: none; display: flex; align-items: center; justify-content: center;
  background: linear-gradient(135deg, var(--brand), var(--brand2)); color: #fff !important; font-weight: 800; font-size: 1rem;
  box-shadow: 0 6px 18px rgba(79,70,229,.45); }
.brand-name { font-weight: 800; font-size: 1.08rem; color: #fff !important; line-height: 1.2; }
.brand-sub { font-size: .74rem; color: var(--nav-muted) !important; }
.sec { font-size: .68rem; font-weight: 700; letter-spacing: .12em; color: var(--nav-muted) !important; margin: 10px 0 8px 0; }
.flow { position: relative; }
.flow-item { display: flex; gap: 11px; align-items: center; padding: 5px 8px; border-radius: 10px; margin-bottom: 1px; line-height: 1.25; }
.flow-item:hover { background: rgba(255,255,255,.04); }
.flow-num { flex: none; width: 24px; height: 24px; border-radius: 8px; background: rgba(79,70,229,.22); color: #c7d2fe !important;
  font-weight: 700; font-size: .72rem; display: flex; align-items: center; justify-content: center; }
.flow-txt b { color: #fff !important; font-size: .84rem; } .flow-txt span { color: var(--nav-muted) !important; font-size: .76rem; }
.status { display: flex; align-items: center; gap: 8px; padding: 10px 12px; border-radius: 10px; background: rgba(255,255,255,.04);
  border: 1px solid var(--nav-line); font-size: .72rem; white-space: nowrap; color: var(--nav-muted) !important; }
.dot { width: 8px; height: 8px; border-radius: 50%; background: #22c55e; box-shadow: 0 0 0 3px rgba(34,197,94,.2); flex: none; }

/* ============ hero ============ */
.hero { position: relative; overflow: hidden; border-radius: 20px; padding: 26px 30px; margin-bottom: 16px;
  background: radial-gradient(circle at 88% 15%, rgba(167,139,250,.5), transparent 45%),
              linear-gradient(120deg, #1e1b4b 0%, #312e81 45%, #4f46e5 100%); }
.hero h1 { font-size: 2.05rem; font-weight: 800; margin: 0 0 6px 0; letter-spacing: -0.5px; color: #fff !important; padding: 0; }
.hero p { font-size: 1rem; color: #c7d2fe !important; margin: 0 0 14px 0; max-width: 720px; }
.chip { display: inline-block; padding: 5px 12px; margin: 0 6px 6px 0; border-radius: 999px; font-size: .75rem;
  font-weight: 600; background: rgba(255,255,255,.12); border: 1px solid rgba(255,255,255,.22); color: #e0e7ff !important; }

/* ============ agent pipeline ============ */
.pipe { display: grid; grid-template-columns: repeat(6, 1fr); gap: 10px; margin: 4px 0 18px 0; }
.step { background: var(--card); border: 1.5px solid var(--line); border-radius: 16px; padding: 14px 10px; text-align: center; }
.step .ic { font-size: 1.5rem; }
.step .nm { font-weight: 700; color: var(--ink) !important; font-size: .88rem; margin-top: 4px; }
.step .ds { color: var(--muted) !important; font-size: .72rem; margin-top: 2px; line-height: 1.25; }
.step.done { border-color: #a7f3d0; background: #ecfdf5; }
.step.done .nm::after { content: " ✓"; color: var(--ok); }
.step.active { border-color: var(--brand); background: #eef2ff; box-shadow: 0 0 0 4px rgba(79,70,229,.15); }
@media (max-width: 800px) { .pipe { grid-template-columns: repeat(3, 1fr); } }

/* ============ cards ============ */
.qbox { background: var(--card); border: 1px solid var(--line); border-left: 5px solid var(--brand);
  border-radius: 14px; padding: 14px 18px; margin-bottom: 14px; }
.qbox .lbl { font-size: .7rem; font-weight: 700; color: var(--brand) !important; text-transform: uppercase; letter-spacing: .08em; }
.qbox .q { font-size: 1.12rem; font-weight: 700; margin-top: 2px; color: var(--ink) !important; }
.kpis { display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px; margin-bottom: 16px; }
@media (max-width: 800px) { .kpis { grid-template-columns: repeat(2, 1fr); } }
.kpi { background: var(--card); border: 1px solid var(--line); border-radius: 16px; padding: 16px 18px;
  box-shadow: 0 1px 3px rgba(15,23,42,.05); }
.kpi .l { font-size: .72rem; color: var(--muted) !important; font-weight: 700; text-transform: uppercase; letter-spacing: .06em; }
.kpi .v { font-size: 1.65rem; font-weight: 700; color: var(--ink) !important; margin-top: 4px; font-family: 'JetBrains Mono', monospace; }
.kpi .s { font-size: .74rem; color: var(--muted) !important; }
.kpi.score .v { color: var(--sc) !important; }
.verdict { border-radius: 14px; padding: 14px 18px; margin: 4px 0 14px 0; border: 1px solid var(--line); background: var(--card); }
.verdict, .verdict b, .verdict li { color: var(--ink) !important; }
.badge { display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: .7rem; font-weight: 700; margin-right: 6px; }
.b-web { background: #e0f2fe; color: #0369a1 !important; } .b-pdf { background: #fef3c7; color: #92400e !important; }
.b-ok { background: #d1fae5; color: #065f46 !important; } .b-warn { background: #fef3c7; color: #92400e !important; }

/* ============ widgets ============ */
[data-testid="stTabs"] [role="tablist"] { gap: 4px; background: var(--card); padding: 6px; border-radius: 14px;
  border: 1px solid var(--line) !important; box-shadow: none !important; }
[data-testid="stTab"] { border-radius: 10px !important; padding: 8px 16px !important; border: none !important; box-shadow: none !important; }
[data-testid="stTab"] p { color: var(--muted) !important; font-weight: 600; }
[data-testid="stTab"][aria-selected="true"] { background: #eef2ff !important; }
[data-testid="stTab"][aria-selected="true"] p { color: var(--brand) !important; }
[data-testid="stTab"]::before, [data-testid="stTab"]::after { display: none !important; }
[data-testid="stTabs"] [role="tablist"] > :not([data-testid="stTab"]) { background-color: var(--brand) !important; }
[data-testid="stTabPanel"] { padding-top: 12px; }
[data-testid="stTabPanel"] h2 { font-size: 1.3rem !important; margin-top: .6rem; }
[data-testid="stTabPanel"] h3 { font-size: 1.08rem !important; }
[data-testid="stTabPanel"] table { font-size: .9rem; }
[data-testid="stMain"] [data-testid="stLayoutWrapper"] > div { border-color: var(--line) !important; background: var(--card); }
section[data-testid="stSidebar"] label:has(input[role="switch"]) > div:not([data-testid]) { background: #334155 !important; }
section[data-testid="stSidebar"] label[data-selected="true"]:has(input[role="switch"]) > div:not([data-testid]) { background: var(--brand) !important; }
[data-testid="stMain"] div.stButton > button:not([kind^="primary"]), [data-testid="stMain"] div.stDownloadButton > button:not([kind^="primary"]) {
  border-radius: 12px; font-weight: 600; background: var(--card) !important; border: 1px solid var(--line) !important; color: var(--ink) !important; }
[data-testid="stMain"] div.stButton > button:not([kind^="primary"]) p { color: var(--ink) !important; }
button[kind^="primary"] { background: linear-gradient(120deg, var(--brand), var(--brand2)) !important;
  border: none !important; color: #fff !important; border-radius: 12px !important; }
button[kind^="primary"] p { color: #fff !important; }
button[kind^="primary"]:hover { filter: brightness(1.08); }
[data-testid="stVerticalBlockBorderWrapper"] h2 { font-size: 1.3rem; margin-top: .6rem; }
[data-testid="stVerticalBlockBorderWrapper"] h3 { font-size: 1.08rem; }
[data-testid="stVerticalBlockBorderWrapper"] table { font-size: .9rem; }
.trace { width: 100%; border-collapse: separate; border-spacing: 0; background: var(--card); border: 1px solid var(--line);
  border-radius: 14px; overflow: hidden; font-size: .86rem; }
.trace th { background: var(--soft); color: var(--muted) !important; font-size: .7rem; text-transform: uppercase; letter-spacing: .06em;
  text-align: left; padding: 10px 14px; border-bottom: 1px solid var(--line); }
.trace td { padding: 9px 14px; border-bottom: 1px solid var(--line); color: var(--ink) !important; }
.trace th, .trace td { border-left: none !important; border-right: none !important; border-top: none !important; }
.trace tr:last-child td { border-bottom: none; } .trace td.n { text-align: right; font-family: 'JetBrains Mono', monospace; }
.footer { text-align: center; color: var(--muted) !important; font-size: .78rem; margin-top: 26px; }
</style>
"""

STEPS = [  # (graph node, icon, name, short description)
    ("planner", "🧭", "Planner", "splits the question"),
    ("human_review", "👤", "You", "approve the plan"),
    ("researcher", "🌐", "Researcher", "web + PDF vector search"),
    ("analyst", "📊", "Analyst", "facts & numbers"),
    ("writer", "✍️", "Writer", "cited report"),
    ("critic", "🧐", "Critic", "fact-check & loop"),
]


def html(block):
    """Render raw HTML (lines are stripped so Markdown never turns them into code blocks)."""
    st.markdown("\n".join(line.strip() for line in block.splitlines()), unsafe_allow_html=True)


def pipeline_html(done=(), active=None):
    cells = []
    for key, icon, name, desc in STEPS:
        cls = "active" if key == active else ("done" if key in done else "")
        cells.append(f'<div class="step {cls}"><div class="ic">{icon}</div>'
                     f'<div class="nm">{name}</div><div class="ds">{desc}</div></div>')
    return f'<div class="pipe">{"".join(cells)}</div>'


def kpi(label, value, sub="", extra_cls="", style=""):
    return (f'<div class="kpi {extra_cls}" style="{style}"><div class="l">{label}</div>'
            f'<div class="v">{value}</div><div class="s">{sub}</div></div>')


ss = st.session_state
ss.setdefault("stage", "input")      # input → review → done
html(CSS)

if not GROQ_API_KEY:
    st.error("🔑 GROQ_API_KEY is missing. Add it in Manage app → Settings → Secrets.")
    st.stop()

# ---------------- sidebar ----------------
with st.sidebar:
    html('<div class="brand"><div class="logo">RX</div><div>'
         '<div class="brand-name">Research Agent X</div>'
         '<div class="brand-sub">Multi-agent Agentic RAG</div></div></div>')
    st.divider()
    html('<div class="sec">SETTINGS</div>')
    models = list_chat_models(GROQ_API_KEY)
    wanted = get_secret("MODEL_NAME")
    MODEL = st.selectbox("🧠 Model", models, index=models.index(wanted) if wanted in models else 0)
    human_in_loop = st.toggle("👤 Review plan before research", value=True)
    pdfs = st.file_uploader("📄 Knowledge base (PDFs, optional)", type="pdf", accept_multiple_files=True,
                            help="Chunked, embedded and searched with FAISS alongside the web.")
    st.divider()
    flow = "".join(f'<div class="flow-item"><div class="flow-num">{i}</div>'
                   f'<div class="flow-txt"><b>{name}</b><br><span>{desc}</span></div></div>'
                   for i, (_, _, name, desc) in enumerate(STEPS, 1))
    html(f'<div class="sec">AGENT PIPELINE</div><div class="flow">{flow}</div>')
    st.divider()
    html(f'<div class="status"><div class="dot"></div>Online · {MAX_REVISIONS} critic loops · {TODAY}</div>')
    st.write("")
    if st.button("🔄  New research", width="stretch"):
        ss.clear()
        st.rerun()

# ---------------- hero ----------------
html("""
<div class="hero">
  <h1>🔎 Research Agent X</h1>
  <p>Ask a question. A team of AI agents plans the research, searches the web and your PDFs,
  writes a cited report and fact-checks it before you see it.</p>
  <span class="chip">LangGraph multi-agent</span><span class="chip">Agentic RAG</span>
  <span class="chip">FAISS vector search</span><span class="chip">Human-in-the-loop</span>
  <span class="chip">Self-correcting critic</span><span class="chip">Groq LLM</span>
</div>
""")


def config():
    return {"configurable": {"thread_id": ss.thread_id}}


def run_agents(inputs, done_before=()):
    """Run the graph, lighting up the pipeline and logging each agent live."""
    done = set(done_before)
    pipe = st.empty()
    pipe.markdown(pipeline_html(done, "researcher" if inputs is None else "planner"), unsafe_allow_html=True)
    with st.status("🤖 Agents are working...", expanded=True) as status:
        try:
            for chunk in ss.graph.stream(inputs, config(), stream_mode="updates"):
                for node, update in chunk.items():
                    if node.startswith("__"):
                        continue
                    done.add(node)
                    nxt = {"planner": "human_review", "human_review": "researcher", "researcher": "analyst",
                           "analyst": "writer", "writer": "critic"}.get(node)
                    pipe.markdown(pipeline_html(done, nxt), unsafe_allow_html=True)
                    for ev in (update or {}).get("trace", []):
                        st.write(f"**{ev['agent']}**: {ev['summary']} · {ev['seconds']}s")
            status.update(label="✅ Agents finished", state="complete", expanded=False)
        except Exception as e:
            status.update(label="❌ Something went wrong", state="error")
            msg = str(e)
            if "429" in msg or "rate limit" in msg.lower():
                st.warning("⏳ Groq free-tier limit reached. Wait one minute, then click 🔄 New research. "
                           "Or pick a smaller model in the sidebar.")
            else:
                st.error(f"{type(e).__name__}: {msg[:600]}")
            st.stop()
    return ss.graph.get_state(config())


def start_research(question):
    ss.thread_id = str(uuid.uuid4())
    ss.graph = build_graph(human_in_loop)
    chunks = []
    if pdfs:
        with st.spinner("📚 Reading, chunking and embedding your PDFs..."):
            chunks = pdf_to_chunks(pdfs)
        st.toast(f"📚 Indexed {len(chunks)} chunks from {len(pdfs)} PDF(s) into the vector index")
    snapshot = run_agents({"question": question, "doc_chunks": chunks})
    if snapshot.next:
        ss.stage = "review"
    else:
        ss.result, ss.stage = snapshot.values, "done"
    st.rerun()


# ---------------- stage 1: ask ----------------
if ss.stage == "input":
    html(pipeline_html())
    with st.form("ask", border=True):
        question = st.text_input("What do you want to research?",
                                 placeholder="e.g. Compare Tata, Ola and Ather electric scooters in India")
        submitted = st.form_submit_button("🚀 Start research", type="primary", width="stretch")
    examples = ["Compare Tata, Ola and Ather electric scooters in India",
                "How is UPI adoption growing in rural India?",
                "What are the latest trends in small language models?"]
    st.caption("✨ Or try an example")
    cols = st.columns(len(examples))
    for col, ex in zip(cols, examples):
        if col.button(ex, width="stretch"):
            start_research(ex)
    if submitted and question.strip():
        start_research(question.strip())

# ---------------- stage 2: human reviews the plan ----------------
elif ss.stage == "review":
    values = ss.graph.get_state(config()).values
    html(pipeline_html({"planner"}, "human_review"))
    html(f'<div class="qbox"><div class="lbl">Research question</div><div class="q">{escape(values["question"])}</div></div>')
    st.subheader("👤 Your turn: review the research plan")
    st.caption("The Planner suggested these searches. Edit, delete or add lines (one per line), then approve.")
    edited = st.text_area("Plan", "\n".join(values["plan"]), height=170, label_visibility="collapsed")
    if st.button("✅ Approve & start research", type="primary", width="stretch"):
        plan = [line.strip() for line in edited.splitlines() if line.strip()]
        if not plan:
            st.warning("Add at least one sub-question.")
            st.stop()
        ss.graph.update_state(config(), {"plan": plan})
        ss.result, ss.stage = run_agents(None, done_before={"planner", "human_review"}).values, "done"
        st.rerun()

# ---------------- stage 3: results ----------------
elif ss.stage == "done" and ss.get("result"):
    r = ss.result
    trace = r.get("trace", [])
    critique = r.get("critique", {})
    sources = r.get("sources", [])
    score = critique.get("score", 0) or 0
    n_pdf = sum(s["url"].startswith("pdf://") for s in sources)
    score_color = "#059669" if score >= 8 else ("#d97706" if score >= 5 else "#dc2626")

    html(pipeline_html({k for k, *_ in STEPS}))
    html(f'<div class="qbox"><div class="lbl">Research question</div><div class="q">{escape(r["question"])}</div></div>')
    html('<div class="kpis">'
         + kpi("Critic score", f"{score}/10", critique.get("verdict", "").replace("_", " "), "score", f"--sc:{score_color}")
         + kpi("Sources", len(sources), f"{len(sources) - n_pdf} web · {n_pdf} PDF")
         + kpi("Critic loops", r.get("revisions", 0), f"max {MAX_REVISIONS}")
         + kpi("Tokens", f"{sum(e['tokens'] for e in trace):,}", MODEL.split("/")[-1])
         + kpi("Time", f"{sum(e['seconds'] for e in trace):.0f}s", f"{len(trace)} agent steps")
         + '</div>')

    tab1, tab2, tab3, tab4 = st.tabs(["📄  Report", "📊  Analysis", f"🌐  Sources ({len(sources)})", "🔍  Agent trace"])

    with tab1:
        report = r.get("report", "")
        with st.container(border=True):
            st.markdown(report)
        refs = "\n".join(f"[{s['id']}] {s['title']}: {s['url']}" for s in sources)
        st.download_button("⬇️ Download report (.md)", f"# {r['question']}\n\n{report}\n\n## Sources\n{refs}",
                           file_name="research_report.md", type="primary")

    with tab2:
        chart = r.get("chart")
        if chart:
            with st.container(border=True):
                st.markdown(f"**📈 {chart['title']}**")
                st.bar_chart(pd.DataFrame({chart.get("unit") or "value": chart["values"]}, index=chart["labels"]),
                             color="#4f46e5")
        with st.container(border=True):
            st.markdown("**🔑 Key findings from the Analyst**")
            st.markdown(r.get("analysis", ""))

    with tab3:
        for s in sources:
            is_pdf = s["url"].startswith("pdf://")
            badge = '<span class="badge b-pdf">📄 PDF</span>' if is_pdf else '<span class="badge b-web">🌐 WEB</span>'
            sim = f'<span class="badge b-ok">similarity {s["score"]}</span>' if "score" in s else ""
            with st.container(border=True):
                html(f'{badge}{sim}<b>[{s["id"]}] {escape(s["title"])}</b>')
                st.caption(f"Found by query: {s['query']}")
                st.write(s["content"][:500] + ("…" if len(s["content"]) > 500 else ""))
                if not is_pdf:
                    st.markdown(f"[Open source ↗]({s['url']})")

    with tab4:
        verdict = critique.get("verdict", "-")
        vcls = "b-ok" if verdict == "approve" else "b-warn"
        issues = "".join(f"<li>{escape(i)}</li>" for i in critique.get("issues", [])) or "<li>No issues found</li>"
        html(f'<div class="verdict"><span class="badge {vcls}">{verdict.replace("_", " ").upper()}</span>'
             f'<b>Final critic verdict · {score}/10</b><ul style="margin:8px 0 0 0">{issues}</ul></div>')
        st.caption("Every agent step with latency and token usage (observability).")
        rows = "".join(f'<tr><td><b>{escape(e["agent"])}</b></td><td>{escape(e["summary"])}</td>'
                       f'<td class="n">{e["tokens"]:,}</td><td class="n">{e["seconds"]:.2f}s</td></tr>' for e in trace)
        html(f'<table class="trace"><tr><th>Agent</th><th>What it did</th><th style="text-align:right">Tokens</th>'
             f'<th style="text-align:right">Time</th></tr>{rows}</table>')

html('<div class="footer">Built with LangGraph · Streamlit · Groq · FAISS — Research Agent X</div>')

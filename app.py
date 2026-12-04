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
    plan, tok, s = ask_structured(Plan, f"""You are a research planner.
Break the question into 3-5 short web search queries covering different angles
(facts, numbers, recent news, comparisons).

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
    return {"analysis": a.findings, "chart": chart,
            "trace": log("📊 Analyst", "findings ready" + (" + chart" if chart else ""), tok, s)}


def writer(state):
    fix = ""
    if state.get("feedback"):
        fix = (f"\n\nA reviewer rejected your last draft. Fix these issues:\n{state['feedback']}"
               f"\n\nLast draft:\n{state.get('report', '')}")
    report, tok, s = ask_text(f"""You are a senior research writer. Write a markdown report with these sections:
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
    return {"report": report, "trace": log("✍️ Writer", "revised draft" if fix else "first draft", tok, s)}


def critic(state):
    try:
        c, tok, s = ask_structured(Critique, f"""You are a strict fact-checker. Compare the report with the sources.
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
ss = st.session_state
ss.setdefault("stage", "input")      # input → review → done

if not GROQ_API_KEY:
    st.error("🔑 GROQ_API_KEY is missing. Add it in Manage app → Settings → Secrets.")
    st.stop()

with st.sidebar:
    st.title("🔎 Research Agent X")
    st.caption("A team of AI agents that researches, writes and fact-checks its own work.")

    models = list_chat_models(GROQ_API_KEY)
    wanted = get_secret("MODEL_NAME")
    MODEL = st.selectbox("🧠 Model", models, index=models.index(wanted) if wanted in models else 0)

    human_in_loop = st.toggle("👤 Review plan before research", value=True)
    pdfs = st.file_uploader("📄 Add your own PDFs (optional)", type="pdf", accept_multiple_files=True)

    st.divider()
    st.markdown("**How it works**\n\n"
                "1. 🧭 **Planner** splits your question\n"
                "2. 👤 **You** approve the plan\n"
                "3. 🌐 **Researcher** web search + vector search (FAISS) in your PDFs\n"
                "4. 📊 **Analyst** extracts facts & numbers\n"
                "5. ✍️ **Writer** drafts a cited report\n"
                "6. 🧐 **Critic** fact-checks, sends back if wrong ↺")
    st.caption(f"Max critic loops: {MAX_REVISIONS}")
    if st.button("🔄 New research", width="stretch"):
        ss.clear()
        st.rerun()


def config():
    return {"configurable": {"thread_id": ss.thread_id}}


def run_agents(inputs):
    """Run the graph and show each agent's progress live."""
    with st.status("🤖 Agents are working...", expanded=True) as status:
        try:
            for chunk in ss.graph.stream(inputs, config(), stream_mode="updates"):
                for node, update in chunk.items():
                    if node.startswith("__") or not update:
                        continue
                    for ev in update.get("trace", []):
                        st.write(f"**{ev['agent']}**: {ev['summary']} ({ev['seconds']}s)")
            status.update(label="✅ Done", state="complete", expanded=False)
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


# ---------- Stage 1: ask ----------
st.header("🔎 Research Agent X")
st.caption("Ask a question. A team of AI agents will plan, search, analyse, write and fact-check a report for you.")

if ss.stage == "input":
    with st.form("ask"):
        question = st.text_input("Your research question",
                                 placeholder="Compare Tata, Ola and Ather electric scooters in India")
        submitted = st.form_submit_button("🚀 Start research", type="primary")
    examples = ["Compare Tata, Ola and Ather electric scooters in India",
                "How is UPI adoption growing in rural India?",
                "What are the latest trends in small language models?"]
    st.caption("Or try an example:")
    cols = st.columns(len(examples))
    for col, ex in zip(cols, examples):
        if col.button(ex, width="stretch"):
            start_research(ex)
    if submitted and question.strip():
        start_research(question.strip())

# ---------- Stage 2: human reviews the plan ----------
elif ss.stage == "review":
    values = ss.graph.get_state(config()).values
    st.info(f"**Question:** {values['question']}")
    st.subheader("🧭 Review the research plan")
    st.caption("Edit, delete or add sub-questions (one per line), then approve.")
    edited = st.text_area("Plan", "\n".join(values["plan"]), height=170, label_visibility="collapsed")
    if st.button("✅ Approve & start research", type="primary"):
        plan = [line.strip() for line in edited.splitlines() if line.strip()]
        if not plan:
            st.warning("Add at least one sub-question.")
            st.stop()
        ss.graph.update_state(config(), {"plan": plan})
        ss.result, ss.stage = run_agents(None).values, "done"
        st.rerun()

# ---------- Stage 3: results ----------
elif ss.stage == "done" and ss.get("result"):
    r = ss.result
    trace = r.get("trace", [])
    critique = r.get("critique", {})
    sources = r.get("sources", [])

    st.info(f"**Question:** {r['question']}")
    cols = st.columns(5)
    cols[0].metric("🧐 Critic score", f"{critique.get('score', '-')}/10")
    cols[1].metric("🌐 Sources", len(sources))
    cols[2].metric("🔁 Critic loops", r.get("revisions", 0))
    cols[3].metric("🔢 Tokens", f"{sum(e['tokens'] for e in trace):,}")
    cols[4].metric("⏱️ Time", f"{sum(e['seconds'] for e in trace):.1f}s")

    tab1, tab2, tab3, tab4 = st.tabs(["📄 Report", "📊 Analysis", "🌐 Sources", "🔍 Agent trace"])

    with tab1:
        report = r.get("report", "")
        st.markdown(report)
        refs = "\n".join(f"[{s['id']}] {s['title']}: {s['url']}" for s in sources)
        st.download_button("⬇️ Download report (.md)", f"# {r['question']}\n\n{report}\n\n## Sources\n{refs}",
                           file_name="research_report.md")

    with tab2:
        chart = r.get("chart")
        if chart:
            st.subheader(chart["title"])
            st.bar_chart(pd.DataFrame({chart.get("unit") or "value": chart["values"]}, index=chart["labels"]))
        st.markdown(r.get("analysis", ""))

    with tab3:
        for s in sources:
            is_pdf = s["url"].startswith("pdf://")
            with st.expander(f"{'📄' if is_pdf else '🌐'} [{s['id']}] {s['title']}"):
                score = f" · similarity {s['score']}" if "score" in s else ""
                st.caption(f"Found by: {s['query']}{score}")
                st.write(s["content"])
                if not is_pdf:
                    st.markdown(f"[Open source]({s['url']})")

    with tab4:
        st.caption("Every agent step with time and token usage (observability).")
        st.dataframe(pd.DataFrame(trace), width="stretch", hide_index=True)
        st.subheader("Final critic verdict")
        st.json(critique)

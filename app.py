"""Research Agent X: multi-agent research assistant (LangGraph + Streamlit + Groq)."""
import operator
import os
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated, Literal, TypedDict

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

st.set_page_config(page_title="Research Agent X", page_icon="🔎", layout="wide")
load_dotenv()


# ============ 0. SETTINGS & SECRETS ============
def get_secret(name, default=None):
    """Read from Streamlit Secrets first, then environment variables / .env."""
    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return os.getenv(name, default)


GROQ_API_KEY = get_secret("GROQ_API_KEY")
PREFERRED_MODELS = ["openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b"]
MAX_REVISIONS = int(get_secret("MAX_REVISIONS", "2"))
MAX_SOURCES, CHARS_PER_SOURCE = 12, 700   # keeps prompts small for Groq's free tier
SKIP_WORDS = ("whisper", "orpheus", "guard", "safeguard", "tts", "compound")  # not chat models

if not GROQ_API_KEY:
    st.error("🔑 GROQ_API_KEY is missing. Add it in Manage app → Settings → Secrets.")
    st.stop()


@st.cache_data(ttl=3600, show_spinner=False)
def available_chat_models(api_key):
    """Ask Groq which models exist right now, so a retired model never breaks the app."""
    try:
        from groq import Groq
        ids = [m.id for m in Groq(api_key=api_key).models.list().data]
        ids = [i for i in ids if not any(w in i.lower() for w in SKIP_WORDS)]
    except Exception:
        ids = []
    ordered = [m for m in PREFERRED_MODELS if m in ids] + sorted(m for m in ids if m not in PREFERRED_MODELS)
    return ordered or PREFERRED_MODELS


MODEL = None  # chosen in the sidebar below


# ============ 1. SHARED STATE ============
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
    trace: Annotated[list[dict], operator.add]


# ============ 2. STRUCTURED OUTPUT FORMATS ============
class Plan(BaseModel):
    sub_questions: list[str] = Field(description="3-5 short, specific web search queries")

class ChartSpec(BaseModel):
    title: str
    labels: list[str]
    values: list[float]
    unit: str = Field(description="e.g. '%', 'units', 'INR crore'")

class Analysis(BaseModel):
    findings: str = Field(description="Markdown bullet points, each ending with citations like [1] or [2][4]")
    chart: ChartSpec | None = Field(default=None, description="Only if sources contain 3-8 comparable numbers. Never invent numbers.")

class Critique(BaseModel):
    score: int = Field(description="Quality score from 1 to 10")
    verdict: Literal["approve", "revise", "research_more"]
    issues: list[str] = Field(description="Specific problems found")
    new_queries: list[str] = Field(default_factory=list, description="1-3 new searches, only if verdict is research_more")


# ============ 3. HELPERS ============
def get_llm(temp=0.2):
    return ChatGroq(model=MODEL, temperature=temp, max_retries=3, api_key=GROQ_API_KEY)

def ask_structured(schema, prompt, temp=0.2):
    start = time.perf_counter()
    out = get_llm(temp).with_structured_output(schema, include_raw=True).invoke(prompt)
    if out.get("parsed") is None:
        raise ValueError(f"AI returned a bad {schema.__name__}: {out.get('parsing_error')}")
    usage = getattr(out["raw"], "usage_metadata", None) or {}
    return out["parsed"], usage.get("total_tokens", 0), time.perf_counter() - start

def ask_text(prompt, temp=0.3):
    start = time.perf_counter()
    msg = get_llm(temp).invoke(prompt)
    usage = getattr(msg, "usage_metadata", None) or {}
    return msg.content, usage.get("total_tokens", 0), time.perf_counter() - start

def log(agent, summary, tokens=0, secs=0.0):
    return [{"agent": agent, "summary": summary, "tokens": tokens, "seconds": round(secs, 2)}]

def format_sources(sources):
    return "\n\n".join(
        f"[{s['id']}] {s['title']} ({s['url']})\n{s['content'][:CHARS_PER_SOURCE]}"
        for s in sources[:MAX_SOURCES]
    )

def web_search(query, k=4):
    try:
        from ddgs import DDGS
        with DDGS() as d:
            return [{"title": r.get("title", ""), "url": r.get("href", ""), "content": r.get("body", "")}
                    for r in d.text(query, max_results=k)]
    except Exception as e:
        print(f"Search failed for '{query}': {e}")
        return []

def pdf_to_chunks(files, size=1000):
    from pypdf import PdfReader
    chunks = []
    for f in files:
        for page_no, page in enumerate(PdfReader(f).pages, 1):
            text = (page.extract_text() or "").strip()
            for i in range(0, len(text), size):
                chunks.append({"title": f"{f.name} (page {page_no})", "url": f"pdf://{f.name}#page={page_no}-{i}",
                               "content": text[i:i + size]})
    return chunks

def search_docs(query, chunks, k=2):
    words = {w for w in re.findall(r"\w+", query.lower()) if len(w) > 3}
    scored = [(sum(w in c["content"].lower() for w in words), c) for c in chunks]
    return [c for score, c in sorted(scored, key=lambda x: -x[0])[:k] if score > 0]


# ============ 4. THE AGENTS ============
def planner(state):
    plan, tok, s = ask_structured(Plan, f"""You are a research planner.
Break the question into 3-5 short web search queries covering different angles
(facts, numbers, recent news, comparisons).

Question: {state['question']}""")
    return {"plan": plan.sub_questions, "sources": [], "revisions": 0, "feedback": "",
            "trace": log("🧭 Planner", f"made {len(plan.sub_questions)} sub-questions", tok, s)}


def researcher(state):
    critique = state.get("critique") or {}
    queries = critique["new_queries"] if critique.get("verdict") == "research_more" else state["plan"]
    sources = list(state.get("sources", []))
    seen = {s["url"] for s in sources}
    start = time.perf_counter()

    with ThreadPoolExecutor(max_workers=3) as pool:          # ⚡ parallel web searches
        web_results = list(pool.map(web_search, queries))

    for q, results in zip(queries, web_results):
        doc_hits = search_docs(q, state.get("doc_chunks", []))   # 📄 your PDFs first
        for r in doc_hits + results:
            if r["url"] and r["url"] not in seen:
                seen.add(r["url"])
                sources.append({"id": len(sources) + 1, "query": q, **r})

    return {"sources": sources,
            "trace": log("🌐 Researcher", f"{len(queries)} searches → {len(sources)} sources", 0, time.perf_counter() - start)}


def analyst(state):
    if not state["sources"]:
        return {"analysis": "_No sources found. Try again or rephrase the question._", "chart": None,
                "trace": log("📊 Analyst", "no sources to analyse")}
    a, tok, s = ask_structured(Analysis, f"""You are a data analyst. Using ONLY the sources below,
list the key findings as bullet points, each ending with citations like [2].
Prefer numbers, dates and names. Mention where sources disagree.
Add a chart only if the sources contain real comparable numbers.

Question: {state['question']}

Sources:
{format_sources(state['sources'])}""")
    chart = a.chart.model_dump() if a.chart and len(a.chart.labels) == len(a.chart.values) > 0 else None
    return {"analysis": a.findings, "chart": chart,
            "trace": log("📊 Analyst", "findings ready" + (" + chart" if chart else ""), tok, s)}


def writer(state):
    fix = ""
    if state.get("feedback"):
        fix = f"\n\nA reviewer rejected your last draft. Fix these issues:\n{state['feedback']}\n\nLast draft:\n{state['report']}"
    report, tok, s = ask_text(f"""You are a senior research writer. Write a markdown report with:
## Summary  ## Key Findings  ## Details (use a table if useful)  ## Conclusion
Every factual claim must cite a source like [2]. Use only the material below. Do not add a reference list.

Question: {state['question']}

Analyst findings:
{state['analysis']}

Sources:
{format_sources(state['sources'])}{fix}""")
    return {"report": report, "trace": log("✍️ Writer", "revised draft" if fix else "first draft", tok, s)}


def critic(state):
    c, tok, s = ask_structured(Critique, f"""You are a strict fact-checker. Compare the report with the sources.
Check: 1) is every claim supported by a cited source? 2) does it fully answer the question? 3) are citations present?
- "approve" if score >= 8 and no unsupported claims
- "research_more" if important information is missing from the sources (give 1-3 new_queries)
- "revise" if the sources are enough but the report has errors

Question: {state['question']}

Report:
{state['report']}

Sources:
{format_sources(state['sources'])}""", temp=0)
    score = max(1, min(10, c.score))
    return {"critique": {**c.model_dump(), "score": score},
            "feedback": "\n".join(f"- {i}" for i in c.issues),
            "revisions": state.get("revisions", 0) + 1,
            "trace": log("🧐 Critic", f"score {score}/10 → {c.verdict}", tok, s)}


# ============ 5. CONNECT THE AGENTS (LangGraph) ============
def route_after_critic(state):
    verdict = state["critique"]["verdict"]
    if verdict == "approve" or state["revisions"] >= MAX_REVISIONS:
        return "end"
    if verdict == "research_more" and state["critique"].get("new_queries"):
        return "researcher"
    return "writer"


def build_graph(human_in_loop=True):
    g = StateGraph(ResearchState)
    g.add_node("planner", planner)
    g.add_node("human_review", lambda state: {})   # pause point for the human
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


# ============ 6. STREAMLIT UI ============
ss = st.session_state
ss.setdefault("stage", "input")    # input → review → done

with st.sidebar:
    st.title("🔎 Research Agent X")
    st.caption("A team of AI agents that researches, writes and fact-checks.")

    models = available_chat_models(GROQ_API_KEY)
    wanted = get_secret("MODEL_NAME")
    default_idx = models.index(wanted) if wanted in models else 0
    MODEL = st.selectbox("🧠 Model", models, index=default_idx)

    human_in_loop = st.toggle("👤 Review plan before research", value=True)
    pdfs = st.file_uploader("📄 Add your own PDFs (optional)", type="pdf",
                            accept_multiple_files=True, key="pdfs")
    st.divider()
    st.markdown("**Agent flow**\n\n🧭 Planner → 👤 You → 🌐 Researcher → 📊 Analyst → ✍️ Writer → 🧐 Critic ↺")
    st.markdown(f"**Max critic loops:** {MAX_REVISIONS}")
    if st.button("🔄 New research", width="stretch"):
        ss.clear()
        st.rerun()


def config():
    return {"configurable": {"thread_id": ss.thread_id}}


def run_agents(inputs):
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
            st.error(f"{type(e).__name__}: {e}")
            if "rate" in str(e).lower() or "429" in str(e):
                st.info("⏳ Groq free-tier limit reached. Wait one minute and try again, or pick a smaller model in the sidebar.")
            st.stop()
    return ss.graph.get_state(config())


st.header("Ask a research question")
question = st.text_input("Question", key="question", disabled=ss.stage != "input",
                         placeholder="Compare Tata, Ola and Ather electric scooters in India")

# ---- Stage 1: plan ----
if ss.stage == "input" and question:
    ss.thread_id = str(uuid.uuid4())
    ss.graph = build_graph(human_in_loop)
    chunks = pdf_to_chunks(pdfs) if pdfs else []
    snapshot = run_agents({"question": question, "doc_chunks": chunks})
    if snapshot.next:
        ss.stage = "review"
    else:
        ss.result, ss.stage = snapshot.values, "done"
    st.rerun()

# ---- Stage 2: human reviews the plan ----
if ss.stage == "review":
    values = ss.graph.get_state(config()).values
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

# ---- Stage 3: results ----
if ss.stage == "done" and ss.get("result"):
    r = ss.result
    trace = r.get("trace", [])
    critique = r.get("critique", {})

    cols = st.columns(5)
    cols[0].metric("🧐 Critic score", f"{critique.get('score', '-')}/10")
    cols[1].metric("🌐 Sources", len(r.get("sources", [])))
    cols[2].metric("🔁 Critic loops", r.get("revisions", 0))
    cols[3].metric("🔢 Tokens", f"{sum(e['tokens'] for e in trace):,}")
    cols[4].metric("⏱️ Time", f"{sum(e['seconds'] for e in trace):.1f}s")

    tab1, tab2, tab3, tab4 = st.tabs(["📄 Report", "📊 Analysis", "🌐 Sources", "🔍 Agent trace"])

    with tab1:
        st.markdown(r.get("report", ""))
        st.download_button("⬇️ Download report (.md)", r.get("report", ""), file_name="research_report.md")

    with tab2:
        chart = r.get("chart")
        if chart:
            st.subheader(chart["title"])
            st.bar_chart(pd.DataFrame({chart["unit"] or "value": chart["values"]}, index=chart["labels"]))
        st.markdown(r.get("analysis", ""))

    with tab3:
        for s in r.get("sources", []):
            icon = "📄" if s["url"].startswith("pdf://") else "🌐"
            with st.expander(f"{icon} [{s['id']}] {s['title']}"):
                st.caption(f"Found by: {s['query']}")
                st.write(s["content"])
                if not s["url"].startswith("pdf://"):
                    st.markdown(f"[Open source]({s['url']})")

    with tab4:
        st.caption("Every agent step with time and token usage.")
        st.dataframe(pd.DataFrame(trace), width="stretch", hide_index=True)
        st.subheader("Final critic verdict")
        st.json(critique)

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
    return

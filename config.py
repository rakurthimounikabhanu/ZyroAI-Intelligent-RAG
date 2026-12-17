"""Application configuration and environment loading."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=False)

DATA_DIR = BASE_DIR / "data" / "zyro-dynamics-hr-corpus"
INDEX_DIR = BASE_DIR / ".cache" / "faiss"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "openai/gpt-oss-120b"
LANGSMITH_PROJECT = os.getenv("LANGCHAIN_PROJECT", "zyro-rag-challenge")
LANGSMITH_TRACING_ENABLED = os.getenv(
    "ZYRO_LANGSMITH_TRACING",
    os.getenv("LANGCHAIN_TRACING_V2", "false"),
).strip().lower() in {"1", "true", "yes", "on"}
LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGCHAIN_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# LangSmith receives only a redacted request span. Policy text and answer content
# are never sent, even when tracing is enabled.
LANGSMITH_CAPTURE_CONTENT = False

# Prevent implicit LangChain callbacks from exporting prompts or retrieved pages.
# ZyroAI's explicit LangSmith client records only redacted request-level runs.
os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["LANGSMITH_TRACING"] = "false"


def has_policy_documents() -> bool:
    """Return whether the configured policy directory contains PDF files."""
    return DATA_DIR.is_dir() and any(DATA_DIR.glob("*.pdf"))

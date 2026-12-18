"""Streamlit interface for ZyroAI."""

from __future__ import annotations

import re
from pathlib import Path

import streamlit as st

from config import (
    DATA_DIR,
    GROQ_API_KEY,
    LANGSMITH_API_KEY,
    LANGSMITH_TRACING_ENABLED,
)
from rag_engine import REFUSAL, RagEngineError, get_rag_engine
from utils import (
    add_user_message,
    conversation_markdown,
    create_conversation,
    ensure_conversation_state,
)

st.set_page_config(
    page_title="ZyroAI | Intelligent HR Assistant",
    page_icon="✳",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _load_styles() -> None:
    css_path = Path(__file__).parent / "assets" / "styles.css"
    st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def _new_conversation() -> None:
    conversation = create_conversation()
    st.session_state.conversations[conversation["id"]] = conversation
    st.session_state.active_conversation_id = conversation["id"]
    st.session_state.current_view = "Chat"
    st.session_state.confirm_clear = False


def _activate_conversation(conversation_id: str) -> None:
    st.session_state.active_conversation_id = conversation_id
    st.session_state.current_view = "Chat"


def _submit_question(question: str, regenerate_index: int | None = None) -> None:
    conversation = st.session_state.conversations[st.session_state.active_conversation_id]
    question = question.strip()
    if not question:
        return
    if regenerate_index is None:
        add_user_message(conversation, question)
    try:
        with st.spinner("Reviewing the HR policies…"):
            result = get_rag_engine().ask(
                question,
                tracing_enabled=st.session_state.langsmith_tracing,
            )
        response = {
            "role": "assistant",
            "content": result["answer"],
            "sources": result.get("sources", []),
            "retrieved_sources": result.get("retrieved_sources", []),
            "status": result.get("status", "answered"),
            "trace_warning": result.get("trace_warning"),
        }
    except RagEngineError as exc:
        response = {
            "role": "assistant",
            "content": str(exc),
            "sources": [],
            "retrieved_sources": [],
            "status": "error",
            "trace_warning": None,
        }
    except Exception as exc:
        # Do not place exception details or request content in the UI or logs.
        response = {
            "role": "assistant",
            "content": (
                "Something went wrong while preparing your answer. Please try again. "
                f"Error type: {type(exc).__name__}."
            ),
            "sources": [],
            "retrieved_sources": [],
            "status": "error",
            "trace_warning": None,
        }

    if regenerate_index is None:
        conversation["messages"].append(response)
    else:
        conversation["messages"][regenerate_index] = response
    st.rerun()


def _render_sources(message: dict) -> None:
    cited = message.get("sources", [])
    retrieved = message.get("retrieved_sources", [])
    uncited = [source for source in retrieved if source not in cited]
    if cited:
        with st.expander("Policy pages cited in this answer"):
            for source in cited:
                st.markdown(f"- `{source}`")
    if uncited:
        with st.expander("Retrieved pages not cited in this answer"):
            st.caption("These pages were retrieved for context but are not cited as support.")
            for source in uncited:
                st.markdown(f"- `{source}`")
    if message.get("trace_warning"):
        st.caption(message["trace_warning"])


def _render_chat() -> None:
    conversation = st.session_state.conversations[st.session_state.active_conversation_id]
    if not conversation["messages"]:
        st.markdown(
            """
            <section class="welcome">
              <div class="welcome-mark">Z</div>
              <div class="eyebrow">ZYRO DYNAMICS · HR SUPPORT</div>
              <h1>How can I help you today?</h1>
              <p>Get clear, grounded answers from your workplace policies.</p>
            </section>
            """,
            unsafe_allow_html=True,
        )
        suggestions = [
            ("Leave and Time Off", "What leave options and rules are available?"),
            ("Salary and Compensation", "How is compensation structured by grade?"),
            ("Health and Benefits", "What health and insurance benefits are offered?"),
            ("Work From Home", "What are the eligibility rules for working from home?"),
            ("Travel and Expenses", "What travel allowances apply to international trips?"),
            ("Employee Policies", "What policies should employees know about?"),
        ]
        for row in range(3):
            columns = st.columns(2, gap="medium")
            for offset, column in enumerate(columns):
                title, question = suggestions[row * 2 + offset]
                with column:
                    if st.button(
                        f"✳  {title}\n\n{question}",
                        key=f"suggestion_{row}_{offset}",
                        use_container_width=True,
                    ):
                        st.session_state.pending_question = question
                        st.rerun()

    for index, message in enumerate(conversation["messages"]):
        role = message["role"]
        with st.chat_message(role, avatar="✳" if role == "assistant" else "🙂"):
            if role == "assistant" and message.get("status") == "refused":
                st.markdown(f'<div class="refusal">{message["content"]}</div>', unsafe_allow_html=True)
            elif message.get("status") == "error":
                st.error(message["content"])
            else:
                st.markdown(message["content"])
            if role == "assistant":
                _render_sources(message)
                previous = conversation["messages"][index - 1] if index > 0 else None
                if previous and previous["role"] == "user":
                    action_cols = st.columns(2, gap="small")
                    with action_cols[0]:
                        with st.popover("Copy answer", use_container_width=True):
                            st.caption("Use the copy control on the answer below.")
                            st.code(message["content"], language=None)
                    with action_cols[1]:
                        if st.button(
                            "Regenerate",
                            key=f"regenerate_{conversation['id']}_{index}",
                            use_container_width=True,
                        ):
                            _submit_question(previous["content"], regenerate_index=index)

    st.markdown(
        '<div class="disclaimer">AI-generated responses can be incomplete. '
        'Please verify important decisions against official HR policies or contact HR.</div>',
        unsafe_allow_html=True,
    )
    export = conversation_markdown(conversation)
    filename = re.sub(r"[^a-zA-Z0-9-]+", "-", conversation["title"].lower()).strip("-")
    st.download_button(
        "Download conversation",
        data=export,
        file_name=f"zyroai-{filename or 'conversation'}.md",
        mime="text/markdown",
        key=f"download_{conversation['id']}",
    )

    prompt = st.chat_input("Ask about an HR policy…")
    pending = st.session_state.pop("pending_question", None)
    if pending:
        _submit_question(pending)
    elif prompt:
        _submit_question(prompt)


def _render_policies() -> None:
    st.markdown('<div class="page-eyebrow">THE POLICY LIBRARY</div>', unsafe_allow_html=True)
    st.title("HR policy explorer")
    st.write("Explore information extracted directly from the policy PDFs available in this workspace.")
    try:
        catalog = get_rag_engine().get_policy_catalog()
    except RagEngineError as exc:
        st.error(str(exc))
        return
    query = st.text_input("Search documents and policy text", placeholder="Try leave, benefits, travel…")
    query_lower = query.casefold().strip()
    matching = [
        policy
        for policy in catalog
        if not query_lower
        or query_lower in policy["name"].casefold()
        or query_lower in policy["title"].casefold()
        or query_lower in policy["text"].casefold()
    ]
    st.caption(f"{len(matching)} of {len(catalog)} policy documents")
    if not matching:
        st.info("No policy documents match that search.")
    for policy in matching:
        with st.expander(f"{policy['title']}  ·  {policy['pages']} pages"):
            st.caption(f"{policy['name']}  ·  Category: {policy['category']}")
            for page_number, page_text in enumerate(policy["text"].split("\n"), start=1):
                if page_text.strip():
                    st.text(page_text)


def _render_settings() -> None:
    st.markdown('<div class="page-eyebrow">PREFERENCES & PRIVACY</div>', unsafe_allow_html=True)
    st.title("Settings")
    st.write("Your conversations are held in Streamlit session state and are not saved to a database.")
    st.checkbox(
        "Enable privacy-safe LangSmith tracing",
        key="langsmith_tracing",
        help=(
            "Sends redacted request spans to the configured LangSmith project. "
            "Questions, policy text, and generated answers are never sent."
        ),
    )
    if st.session_state.langsmith_tracing:
        if LANGSMITH_API_KEY:
            st.success("Tracing is enabled for project `zyro-rag-challenge` with content redaction.")
        else:
            st.warning("Add LANGCHAIN_API_KEY or LANGSMITH_API_KEY to .env to enable traces.")
    else:
        st.caption("Tracing is off. No data is sent to LangSmith.")


def _render_about() -> None:
    st.markdown('<div class="page-eyebrow">ABOUT ZYROAI</div>', unsafe_allow_html=True)
    st.title("Your Intelligent Workplace Assistant")
    st.write(
        "ZyroAI retrieves relevant pages from the supplied Zyro Dynamics HR PDFs, "
        "reconstructs complete pages, and asks a language model to answer with page citations."
    )
    st.markdown(
        """
        **Built with** Streamlit · LangChain LCEL · FAISS · MMR · MiniLM embeddings · Groq  
        **Privacy** Policy files stay in this local workspace. LangSmith traces are opt-in and redacted.  
        **Important** AI responses are informational; verify decisions against the official policy documents.
        """
    )


def _render_sidebar() -> None:
    with st.sidebar:
        st.markdown(
            '<div class="sidebar-brand"><div class="brand-mark">Z</div>'
            '<div><strong>ZyroAI</strong><small>Your Intelligent Workplace Assistant</small></div></div>',
            unsafe_allow_html=True,
        )
        st.button(
            "＋  New chat",
            use_container_width=True,
            type="primary",
            on_click=_new_conversation,
        )

        st.markdown('<div class="sidebar-label">WORKSPACE</div>', unsafe_allow_html=True)
        st.radio(
            "Workspace section",
            ["Chat", "Policy explorer", "Settings", "About"],
            key="current_view",
            label_visibility="collapsed",
        )
        st.markdown('<div class="sidebar-label">RECENT CONVERSATIONS</div>', unsafe_allow_html=True)
        for conversation_id, conversation in reversed(list(st.session_state.conversations.items())):
            st.button(
                conversation["title"],
                key=f"conversation_{conversation_id}",
                use_container_width=True,
                type="secondary" if conversation_id == st.session_state.active_conversation_id else "tertiary",
                on_click=_activate_conversation,
                args=(conversation_id,),
            )

        if st.button("Clear chat history", use_container_width=True):
            st.session_state.confirm_clear = True
        if st.session_state.confirm_clear:
            st.warning("This removes all conversations from this session.")
            confirm_cols = st.columns(2)
            with confirm_cols[0]:
                if st.button("Confirm clear", key="confirm_clear_history", type="primary"):
                    st.session_state.conversations.clear()
                    st.session_state.active_conversation_id = None
                    ensure_conversation_state(st.session_state)
                    st.session_state.confirm_clear = False
                    st.rerun()
            with confirm_cols[1]:
                if st.button("Cancel", key="cancel_clear_history"):
                    st.session_state.confirm_clear = False
                    st.rerun()

        st.markdown('<div class="sidebar-status-title">SYSTEM STATUS</div>', unsafe_allow_html=True)
        policy_count = len(list(DATA_DIR.glob("*.pdf"))) if DATA_DIR.is_dir() else 0
        if policy_count:
            st.markdown(f'<div class="status-line"><span class="status-dot"></span>{policy_count} policy PDFs found</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="status-line"><span class="status-dot status-off"></span>No policy PDFs found</div>', unsafe_allow_html=True)
        if GROQ_API_KEY:
            st.markdown('<div class="status-line"><span class="status-dot"></span>Groq configured</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="status-line"><span class="status-dot status-off"></span>Groq key missing</div>', unsafe_allow_html=True)
        st.caption("Credentials are never shown in the interface.")


_load_styles()
ensure_conversation_state(st.session_state)
st.session_state.setdefault("current_view", "Chat")
st.session_state.setdefault("confirm_clear", False)
st.session_state.setdefault("langsmith_tracing", LANGSMITH_TRACING_ENABLED)
_render_sidebar()

if st.session_state.current_view == "Policy explorer":
    _render_policies()
elif st.session_state.current_view == "Settings":
    _render_settings()
elif st.session_state.current_view == "About":
    _render_about()
else:
    _render_chat()

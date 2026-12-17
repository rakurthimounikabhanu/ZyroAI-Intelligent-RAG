"""Small, testable helpers for Streamlit conversation state."""

from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4


def create_conversation() -> dict:
    now = datetime.now(timezone.utc).isoformat()
    return {
        "id": uuid4().hex,
        "title": "New conversation",
        "created_at": now,
        "messages": [],
    }


def ensure_conversation_state(state) -> None:
    state.setdefault("conversations", {})
    state.setdefault("active_conversation_id", None)
    if not state["conversations"]:
        conversation = create_conversation()
        state["conversations"][conversation["id"]] = conversation
        state["active_conversation_id"] = conversation["id"]
    elif state["active_conversation_id"] not in state["conversations"]:
        state["active_conversation_id"] = next(iter(state["conversations"]))


def add_user_message(conversation: dict, content: str) -> None:
    conversation["messages"].append({"role": "user", "content": content})
    if conversation["title"] == "New conversation":
        conversation["title"] = content.strip()[:48] or "New conversation"


def conversation_markdown(conversation: dict) -> str:
    lines = [f"# {conversation['title']}", ""]
    for message in conversation["messages"]:
        speaker = "You" if message["role"] == "user" else "ZyroAI"
        lines.extend([f"## {speaker}", "", message["content"], ""])
        if message.get("sources"):
            lines.extend(["Sources cited:", *[f"- {s}" for s in message["sources"]], ""])
    lines.extend(["---", "AI-generated responses should be verified against official HR policies."])
    return "\n".join(lines)

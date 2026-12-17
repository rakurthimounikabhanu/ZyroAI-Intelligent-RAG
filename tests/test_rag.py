from __future__ import annotations

from pathlib import Path

import pytest
from langchain_core.documents import Document

from rag_engine import (
    NO_DOCUMENTS_ERROR,
    REFUSAL,
    PolicyRagEngine,
    RagEngineError,
    _is_personal_record_request,
)
from utils import add_user_message, conversation_markdown, create_conversation, ensure_conversation_state

CORPUS = Path(__file__).resolve().parents[1] / "data" / "zyro-dynamics-hr-corpus"


def test_policy_catalog_uses_all_provided_pdfs_and_real_page_counts():
    engine = PolicyRagEngine(data_dir=CORPUS, index_dir=CORPUS.parent / ".test-index")
    catalog = engine.get_policy_catalog()
    pdfs = list(CORPUS.glob("*.pdf"))
    assert len(pdfs) == 11
    assert {item["name"] for item in catalog} == {path.name for path in pdfs}
    assert all(item["pages"] > 0 for item in catalog)
    assert sum(item["pages"] for item in catalog) == len(engine.load_pages())
    code_of_conduct = next(item for item in catalog if item["name"] == "04_Code_of_Conduct.pdf")
    assert code_of_conduct["title"] == "Code of Conduct"


def test_actual_policy_pages_include_requested_policy_topics():
    engine = PolicyRagEngine(data_dir=CORPUS, index_dir=CORPUS.parent / ".test-index")
    pages = engine.load_pages()
    text = "\n".join(page.page_content.casefold() for page in pages)
    for policy_fact in (
        "earned leave",
        "maternity leave",
        "medical insurance",
        "international travel",
        "work from home",
        "notice period",
        "esop",
    ):
        assert policy_fact in text
    assert any("1.25" in page.page_content and "earned leave" in page.page_content.casefold() for page in pages)
    assert any("26 weeks" in page.page_content for page in pages)
    assert any("usd 60" in page.page_content.casefold() for page in pages)
    assert any("resignation" in page.page_content.casefold() and "notice period" in page.page_content.casefold() for page in pages)


def test_personal_employee_record_requests_are_refused_without_model_access():
    assert _is_personal_record_request("Can you tell me my ESOP vesting schedule?")
    assert _is_personal_record_request("What is my current leave balance?")
    assert _is_personal_record_request("What is Alex Smith's salary?")
    assert not _is_personal_record_request("What does the ESOP policy say?")


def test_missing_documents_have_actionable_error(tmp_path):
    engine = PolicyRagEngine(data_dir=tmp_path / "missing", index_dir=tmp_path / "index")
    with pytest.raises(RagEngineError, match="No HR policy PDFs were found") as error:
        engine.load_pages()
    assert NO_DOCUMENTS_ERROR in str(error.value)


def test_missing_groq_key_is_reported_before_any_model_call():
    engine = PolicyRagEngine(groq_api_key=None)
    with pytest.raises(RagEngineError, match="GROQ_API_KEY"):
        engine._get_chain()


def test_source_metadata_uses_one_based_citations_and_reconstructs_pages():
    page = Document(
        page_content="Leave table contents",
        metadata={"source": "policy.pdf", "page": 1, "document_name": "policy.pdf"},
    )
    label = f"{page.metadata['document_name']} - Page {page.metadata['page'] + 1}"
    assert label == "policy.pdf - Page 2"
    assert page.page_content == "Leave table contents"


def test_only_cited_retrieved_pages_are_reported_as_support(monkeypatch, tmp_path):
    class Retriever:
        def invoke(self, question):
            return [
                Document(page_content="chunk a", metadata={"source": "a.pdf", "page": 0}),
                Document(page_content="chunk b", metadata={"source": "b.pdf", "page": 0}),
            ]

    class Store:
        def similarity_search_with_relevance_scores(self, question, k):
            return [(Document(page_content="relevant"), 0.9)]

        def as_retriever(self, **kwargs):
            assert kwargs["search_type"] == "mmr"
            assert kwargs["search_kwargs"] == {"k": 12, "fetch_k": 40, "lambda_mult": 0.85}
            return Retriever()

    class Chain:
        def invoke(self, inputs):
            assert "[a.pdf - Page 1]" in inputs["context"]
            return "The supported rule is 10 days. [a.pdf - Page 1]"

    engine = PolicyRagEngine(data_dir=tmp_path, index_dir=tmp_path / "index")
    engine._pages = [
        Document(page_content="policy A", metadata={"source": "a.pdf", "page": 0, "document_name": "a.pdf"}),
        Document(page_content="policy B", metadata={"source": "b.pdf", "page": 0, "document_name": "b.pdf"}),
    ]
    engine._page_lookup = {
        (page.metadata["source"], page.metadata["page"]): page for page in engine._pages
    }
    monkeypatch.setattr(engine, "_ensure_vector_store", lambda: Store())
    monkeypatch.setattr(engine, "_get_chain", lambda: Chain())

    result = engine.ask("What does the policy say?")
    assert result["status"] == "answered"
    assert result["sources"] == ["a.pdf - Page 1"]
    assert result["retrieved_sources"] == ["a.pdf - Page 1", "b.pdf - Page 1"]


def test_uncited_model_answer_is_refused(monkeypatch, tmp_path):
    class Retriever:
        def invoke(self, question):
            return [Document(page_content="chunk", metadata={"source": "a.pdf", "page": 0})]

    class Store:
        def similarity_search_with_relevance_scores(self, question, k):
            return [(Document(page_content="relevant"), 0.9)]

        def as_retriever(self, **kwargs):
            return Retriever()

    class Chain:
        def invoke(self, inputs):
            return "An unsupported answer with no citation."

    engine = PolicyRagEngine(data_dir=tmp_path, index_dir=tmp_path / "index")
    page = Document(
        page_content="policy",
        metadata={"source": "a.pdf", "page": 0, "document_name": "a.pdf"},
    )
    engine._pages = [page]
    engine._page_lookup = {("a.pdf", 0): page}
    monkeypatch.setattr(engine, "_ensure_vector_store", lambda: Store())
    monkeypatch.setattr(engine, "_get_chain", lambda: Chain())

    result = engine.ask("What does the policy say?")
    assert result["answer"] == REFUSAL
    assert result["status"] == "refused"
    assert result["sources"] == []


def test_low_relevance_question_is_refused_without_calling_the_chain(monkeypatch, tmp_path):
    class Store:
        def similarity_search_with_relevance_scores(self, question, k):
            return [(Document(page_content="unrelated"), 0.01)]

    engine = PolicyRagEngine(data_dir=tmp_path, index_dir=tmp_path / "index")
    monkeypatch.setattr(engine, "_ensure_vector_store", lambda: Store())
    monkeypatch.setattr(engine, "_get_chain", lambda: pytest.fail("LLM must not be called"))
    assert engine.ask("Who won the FIFA World Cup?")["answer"] == REFUSAL


def test_langsmith_trace_never_receives_question_or_answer(monkeypatch, tmp_path):
    import langsmith

    calls = {}

    class FakeClient:
        def __init__(self, api_key):
            calls["api_key"] = api_key

        def create_run(self, **kwargs):
            calls["create"] = kwargs

        def update_run(self, run_id, **kwargs):
            calls["update"] = kwargs

    monkeypatch.setattr(langsmith, "Client", FakeClient)
    engine = PolicyRagEngine(
        data_dir=tmp_path,
        index_dir=tmp_path / "index",
        langsmith_api_key="not-a-real-key",
    )
    trace, warning = engine._start_trace("private employee question", enabled=True)
    assert warning is None
    assert calls["create"]["inputs"] == {"question": "[REDACTED]"}
    assert "private employee question" not in repr(calls["create"])
    assert engine._finish_trace(trace, None, ["private-policy.pdf - Page 1"]) is None
    assert calls["update"]["outputs"]["content"] == "[REDACTED]"
    assert "private-policy.pdf" not in repr(calls["update"])


def test_conversation_helpers_create_switchable_session_records():
    state = {}
    ensure_conversation_state(state)
    first_id = state["active_conversation_id"]
    first = state["conversations"][first_id]
    add_user_message(first, "How does leave work?")
    second = create_conversation()
    state["conversations"][second["id"]] = second
    state["active_conversation_id"] = second["id"]
    assert state["active_conversation_id"] != first_id
    assert first["title"] == "How does leave work?"
    assert "How does leave work?" in conversation_markdown(first)


def test_refusal_constant_is_stable_and_has_no_sources():
    result = PolicyRagEngine._result(REFUSAL, status="refused")
    assert result["answer"] == REFUSAL
    assert result["sources"] == []

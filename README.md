# ZyroAI – Intelligent HR Assistant

ZyroAI is a local-first, retrieval-augmented HR policy assistant for Zyro Dynamics Pvt. Ltd. It searches the supplied HR PDFs and answers using retrieved policy pages with document-and-page citations.

> **Confidentiality:** The supplied policy PDFs are confidential. They are excluded from Git, are not included in the deployment instructions, and must not be published or uploaded without authorization. The reported Kaggle score of **89.99** is provided by the project owner and has not been independently reproduced here.

## Problem statement

Employees need a quick way to find accurate answers across multiple HR policies, including details embedded in policy tables. Answers must be traceable to source pages and avoid inventing rules or exposing personal employee records.

## Proposed solution

ZyroAI indexes only the local policy PDFs, retrieves relevant passages using maximum marginal relevance, reconstructs their full source pages, and asks a Groq-hosted language model to answer strictly from that context. Answers must cite exact document/page labels. Out-of-scope requests and personal-record requests are refused.

## RAG architecture

1. `PyPDFLoader` extracts page text and source/page metadata from each PDF.
2. `RecursiveCharacterTextSplitter` creates 700-character chunks with 100-character overlap. Full source pages are retained for answer context and table readability.
3. `sentence-transformers/all-MiniLM-L6-v2` creates normalized CPU embeddings.
4. FAISS indexes and caches the chunks locally under `.cache/faiss/`.
5. MMR retrieves up to 12 chunks from a candidate pool of 40 (`lambda_mult=0.85`); duplicate pages are removed.
6. LCEL composes a prompt, Groq `openai/gpt-oss-120b`, and `StrOutputParser`.
7. Responses are accepted only when they cite one or more exact retrieved page labels. Retrieved-but-uncited pages are displayed separately.

The settings above match the final configuration in the supplied Kaggle notebook. The index is regenerated when source PDFs change.

## Technology stack

Python, Streamlit, LangChain, LCEL, FAISS, HuggingFace sentence-transformers, MMR, Groq, PyPDF, LangSmith, python-dotenv, custom CSS, pytest.

## Features

- Eleven local HR policy PDFs, with a searchable policy explorer and extracted page counts.
- Full-page context, MMR retrieval, page-level citations, and a distinct list of retrieved pages not cited.
- Prompt-injection-resistant instructions, source-grounded refusal, and protection for personal employee-record requests.
- Session-only conversations, conversation switching, new/clear chat controls, suggested questions, answer regeneration, copy, and Markdown download.
- Optional LangSmith trace spans; traces contain redacted placeholders, never policy text, questions, or answers.
- Local setup and credentials status indicators without displaying secret values.

## Installation

Run these commands from the project folder in PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Add your own credentials to `.env`:

```dotenv
GROQ_API_KEY=your_groq_api_key
LANGCHAIN_API_KEY=your_langsmith_api_key
LANGCHAIN_PROJECT=zyro-rag-challenge
ZYRO_LANGSMITH_TRACING=false
```

Keep `.env` private. Do not paste credentials into source code, notebooks, screenshots, or chat messages.

The policy PDFs should remain under `data/zyro-dynamics-hr-corpus/`. The supplied PDFs are present in this workspace but excluded from version control.

## Run locally

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The local-only Streamlit configuration serves the app at **http://localhost:8501**. The first policy question downloads and initializes the embedding model and may take longer than subsequent questions. The embedding model and FAISS index are then cached locally.

The interface supports narrow screens, keeps the chat input clear of the suggestion cards, and presents citations separately from other retrieved pages. The privacy-safe LangSmith setting records only redacted request-level traces.

## Environment configuration and LangSmith

- Tracing defaults to **off**. Enable “privacy-safe LangSmith tracing” in Settings or set `ZYRO_LANGSMITH_TRACING=true`.
- Configure `LANGCHAIN_API_KEY` (or `LANGSMITH_API_KEY`) and `LANGCHAIN_PROJECT=zyro-rag-challenge`.
- ZyroAI creates a request-level LangSmith run with `[REDACTED]` input/output values and source-count metadata. It does not enable automatic LangChain prompt tracing, so policy text and model prompts are not sent to LangSmith.
- View runs in LangSmith under the `zyro-rag-challenge` project. No credential values are displayed by ZyroAI.
- To disable tracing, leave the toggle off and `ZYRO_LANGSMITH_TRACING=false`.

The Groq provider receives the question and retrieved policy context to generate the answer. Use the application only in accordance with your organization's data-handling authorization.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Tests inspect the actual PDFs for document/page metadata and policy text, verify personal-record refusal and conversation helpers, and exercise refusal/citation handling without making paid model requests. A separate live smoke test may be run by asking the suggested policy questions in the locally running app. Do not treat a live API test as passed unless it was actually completed.

## Deployment

This workspace is configured for **local-only** use. Do not deploy publicly or publish the confidential PDFs without explicit authorization.

For an authorized private Streamlit deployment:

1. Obtain approval for the hosting provider, user access, and policy-data processing.
2. Keep PDFs out of the repository and add them to the host's approved private storage or mount.
3. Set `GROQ_API_KEY`, `LANGCHAIN_API_KEY`, and `LANGCHAIN_PROJECT` via the deployment platform's secret manager.
4. Keep redacted tracing off unless LangSmith use is approved.
5. Use authenticated access and network controls; the current app does not implement employee identity, authorization, or durable conversation storage.
6. Configure a deployment-specific Streamlit server address and verify PDF access, credentials, rate limits, privacy, and citations before enabling users.

The checked-in `.streamlit/config.toml` binds to `127.0.0.1` for local use. A private deployment must supply its own server/network configuration and approved secret storage; no deployment has been performed.

## Known limitations

- Answers depend on text extractable by PyPDF; complex PDF tables or scanned pages may need OCR or review.
- Similarity gating and model citations reduce, but cannot eliminate, retrieval or language-model errors.
- The application has no employee SSO, role-based authorization, or access to personal HR systems; individual employee data is intentionally refused.
- Conversations are session-only and disappear when the session ends or chat history is cleared.
- The supplied `01_Employee_Handbook.pdf` identifies **Acrux Dynamics Pvt. Ltd.**, while the other named policies identify Zyro Dynamics. ZyroAI preserves the documents and may surface this conflict rather than silently changing the source.
- LangSmith currently records only a redacted top-level request run; detailed child traces and prompt contents are intentionally disabled for confidentiality.
- Kaggle score 89.99 is reported by the project owner and is not an application test result.

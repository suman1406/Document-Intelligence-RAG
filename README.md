# Document Intelligence RAG

An experimental retrieval-augmented generation (RAG) API for querying PDF, DOCX and EML documents. It combines document ingestion and indexing with semantic and keyword retrieval, reranking, and structured answers. The project is intended for technical exploration and developer integration, not as a legal adjudication service.

## What is implemented

- Upload, list, delete and query individual documents through FastAPI.
- Document loaders and semantic chunking, Google Generative AI embeddings, and FAISS vector indexing.
- Hybrid retrieval with BM25 keyword search, CrossEncoder reranking and model-based reranking.
- Query decomposition, document summaries and structured Pydantic response schemas.
- PDF page image rendering via PyMuPDF and local document metadata via TinyDB.

## Architecture

```mermaid
flowchart LR
  A[PDF / DOCX / EML] --> B[Load and chunk]
  B --> C[Embedding + FAISS]
  B --> D[BM25]
  Q[Query] --> E[Retrieve and rerank]
  C --> E
  D --> E
  E --> F[Gemini generation]
  F --> G[Structured JSON]
```

- `api.py`: FastAPI routes, uploads and document lifecycle.
- `rag_system.py`: document processing, retrieval, reranking and output models.
- `requirements.txt`: Python dependencies.
- `vercel.json`: deployment configuration; assess hosting limits for large document processing.

## Run locally

Use a Python virtual environment and install dependencies:

```bash
python -m venv .venv
# Activate .venv for your operating system
pip install -r requirements.txt
uvicorn api:app --reload
```

Set `GEMINI_API_KEY` in a local, untracked environment file or shell. The existing code references Google embedding and Gemini 2.5 Pro model identifiers; verify provider availability and quotas before running. Open `http://127.0.0.1:8000/docs` for the interactive API.

| Method | Endpoint |
| --- | --- |
| POST | `/documents/` |
| GET | `/documents/` |
| DELETE | `/documents/{document_id}` |
| POST | `/documents/{document_id}/query/` |
| GET | `/documents/{document_id}/page/{page_number}/image` |

## Boundaries

This is a prototype, not a verified production document service. Retrieval and generated decisions may be incorrect; check excerpts against the source. Use synthetic or authorized documents, protect credentials, and add authentication, tenant isolation, durable storage, monitoring and retention controls before exposing the API publicly. Legal or policy decisions require qualified review. No accuracy benchmark or deployment uptime is asserted here.

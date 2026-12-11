# CareerOS Backend

A FastAPI service that semantically matches a resume against a job description (JD) and produces a grounded skill-gap report.

## Overview

**v1.0 scope: Resume-to-JD Semantic Matcher & Skill-Gap Analyzer.**

1. **Ingest** a PDF resume. It is split into sections (`SUMMARY`, `TECHNICAL SKILLS`, `EXPERIENCE`, `PROJECTS`, `EDUCATION`), tagged with skills, embedded, and stored in PostgreSQL with `pgvector`.
2. **Analyze** a job description. The most relevant resume sections are retrieved by cosine similarity, skill overlap and gaps are computed deterministically with set operations, and Gemini returns a structured JSON report grounded only in the retrieved context.

Skill overlap is computed in code rather than by the LLM, so the matched/missing lists are reproducible and cannot be hallucinated.

## Architecture

```
   Client (PDF / JD text)
            |
            v
  +-------------------+
  |      FastAPI      |  /api/v1/rag/*
  +---------+---------+
            |
            v
  +-------------------+
  |  OOPS PDF Chunker |  pypdf -> sections -> skill sets
  +---------+---------+
            |
            v
  +-------------------+
  |  Gemini Embeddings|  gemini-embedding-001 (768-d, L2-normalised)
  +---------+---------+
            |
            v
  +-------------------+
  | Neon PostgreSQL   |  pgvector, HNSW cosine index
  |    (pgvector)     |
  +---------+---------+
            |  top-k similar sections + set-based skill gaps
            v
  +-------------------+
  | Grounded Gemini   |  gemini-2.5-flash, response_schema=LLMGapReport
  |   JSON Report     |
  +-------------------+
```

## Tech Stack

| Layer            | Technology                                   |
| ---------------- | -------------------------------------------- |
| API framework    | FastAPI, Uvicorn                             |
| Validation       | Pydantic v2, pydantic-settings               |
| Database         | Neon PostgreSQL + `pgvector`                 |
| ORM / driver     | SQLAlchemy 2.0, psycopg 3                    |
| PDF parsing      | pypdf                                        |
| Embeddings       | Gemini `gemini-embedding-001` (768 dims)     |
| Generation       | Gemini `gemini-2.5-flash` (structured JSON)  |
| Testing          | pytest, unittest.mock                        |

## Folder Structure

```
backend/
├── app/
│   ├── api/
│   │   └── routes_match.py      # /api/v1/rag endpoints
│   ├── models/
│   │   └── document.py          # ResumeChunk ORM model
│   ├── schemas/
│   │   └── match.py             # Pydantic request/response schemas
│   ├── services/
│   │   ├── chunker.py           # ResumeParserAndChunker
│   │   ├── embedder.py          # GeminiEmbeddingService
│   │   └── rag_matcher.py       # RAGMatcherService
│   ├── config.py                # Settings loaded from .env
│   ├── db.py                    # Engine, session, init_db()
│   └── main.py                  # FastAPI app
├── tests/
│   └── test_rag.py
├── sample_data/                 # Local sample resumes (git-ignored)
├── .env.example
├── requirements.txt
└── README.md
```

## Local Setup

Prerequisites: Python 3.11+, a Neon (or any pgvector-enabled PostgreSQL) database, and a [Gemini API key](https://aistudio.google.com/apikey).

```powershell
# 1. Create and activate a virtual environment
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment
Copy-Item .env.example .env
# Edit .env: set DATABASE_URL and GEMINI_API_KEY

# 4. Run the API (creates the vector extension and tables on startup)
uvicorn app.main:app --reload

# 5. Run the tests (offline, no API or database needed)
pytest
```

Interactive Swagger docs are available at <http://127.0.0.1:8000/docs>.

### Environment variables

| Variable           | Description                                              |
| ------------------ | -------------------------------------------------------- |
| `DATABASE_URL`     | `postgresql+psycopg://user:pass@host/db?sslmode=require` |
| `GEMINI_API_KEY`   | Google AI Studio API key                                 |
| `EMBEDDING_MODEL`  | Default `gemini-embedding-001`                           |
| `GENERATION_MODEL` | Default `gemini-2.5-flash`                               |
| `EMBEDDING_DIM`    | Default `768`                                            |
| `ALLOWED_ORIGINS`  | Comma-separated CORS origins                             |

## API Specification

### `GET /health`

Liveness probe.

```json
{ "status": "ok" }
```

### `POST /api/v1/rag/ingest-resume`

Uploads a PDF resume. Re-ingesting the same `resume_id` atomically replaces its previous chunks.

- **Content-Type:** `multipart/form-data`
- **Fields:** `resume_id` (string), `file` (PDF, max 10 MB)

```json
{
  "resume_id": "jane-doe",
  "chunks_ingested": 5,
  "sections": ["SUMMARY", "TECHNICAL SKILLS", "EXPERIENCE", "PROJECTS", "EDUCATION"]
}
```

Errors: `400` empty file, `413` too large, `415` not a PDF, `422` no extractable text, `502` Gemini error.

### `POST /api/v1/rag/analyze-jd`

Matches a stored resume against a job description.

Request:

```json
{
  "resume_id": "jane-doe",
  "job_description": "We need a backend engineer with Python, FastAPI, Kubernetes...",
  "top_k": 4
}
```

Response:

```json
{
  "resume_id": "jane-doe",
  "matched_skills": ["fastapi", "python"],
  "missing_skills": ["kubernetes"],
  "retrieved_sections": [
    {
      "section_name": "EXPERIENCE",
      "content": "...",
      "skills": ["fastapi", "aws"],
      "similarity": 0.8123
    }
  ],
  "report": {
    "overall_fit_summary": "...",
    "match_score": 78,
    "strengths": ["..."],
    "gaps": ["..."],
    "recommendations": ["..."]
  }
}
```

Errors: `404` unknown `resume_id`, `422` invalid body, `502` Gemini error.

"""HTTP routes for resume ingestion and JD analysis."""

import os
import tempfile
from functools import lru_cache

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from google.genai import errors as genai_errors
from sqlalchemy.orm import Session

from app.db import get_db
from app.schemas.match import IngestResponse, JDAnalyzeRequest, JDAnalyzeResponse
from app.services.rag_matcher import RAGMatcherService

MAX_UPLOAD_BYTES = 10 * 1024 * 1024

router = APIRouter(prefix="/api/v1/rag", tags=["rag"])


@lru_cache
def get_rag_service() -> RAGMatcherService:
    """Return a process-wide :class:`RAGMatcherService` instance."""
    return RAGMatcherService()


@router.post("/ingest-resume", response_model=IngestResponse)
def ingest_resume(
    resume_id: str = Form(..., min_length=1, max_length=128),
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    service: RAGMatcherService = Depends(get_rag_service),
) -> IngestResponse:
    """Upload a PDF resume, chunk and embed it, and store it by ``resume_id``."""
    filename = (file.filename or "").lower()
    if not filename.endswith(".pdf"):
        raise HTTPException(
            status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "Only PDF files are supported."
        )
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if not data:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Uploaded file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "File exceeds the 10 MB limit."
        )

    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(data)
            tmp_path = tmp.name
        return service.ingest_resume(db, resume_id, tmp_path)
    except ValueError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(exc)) from exc
    except genai_errors.APIError as exc:
        raise HTTPException(
            status.HTTP_502_BAD_GATEWAY, "Upstream Gemini API error."
        ) from exc
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)


@router.post("/analyze-jd", response_model=JDAnalyzeResponse)
def analyze_jd(
    payload: JDAnalyzeRequest,
    db: Session = Depends(get_db),
    service: RAGMatcherService = Depends(get_rag_service),
) -> JDAnalyzeResponse:
    """Match a stored resume against a job description and report skill gaps."""
    try:
        return service.analyze_jd(
            db, payload.resume_id, payload.job_description, payload.top_k
        )
    except LookupError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
    except genai_errors.APIError as exc:
        raise HTTPException(
            status.HTTP_502_BAD_GATEWAY, "Upstream Gemini API error."
        ) from exc

"""Retrieval-augmented resume-to-JD matching."""

from pathlib import Path

from google import genai
from google.genai import types
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.config import settings
from app.models.document import ResumeChunk
from app.schemas.match import (
    IngestResponse,
    JDAnalyzeResponse,
    LLMGapReport,
    RetrievedSection,
)
from app.services.chunker import ResumeParserAndChunker
from app.services.embedder import GeminiEmbeddingService

_PROMPT_TEMPLATE = """You are a career coach analysing how well a resume fits a job.
Use ONLY the resume excerpts and skill lists below. Never invent experience,
employers, or skills that are not present. If evidence is missing, list it as a gap.

JOB DESCRIPTION:
{job_description}

RETRIEVED RESUME EXCERPTS (most relevant first):
{excerpts}

SKILLS PRESENT IN BOTH RESUME AND JD: {matched}
SKILLS REQUIRED BY JD BUT MISSING FROM RESUME: {missing}

Return a JSON report with an overall fit summary, a 0-100 match score,
strengths, gaps, and concrete recommendations."""


class RAGMatcherService:
    """Ingests resumes and analyses them against job descriptions."""

    def __init__(
        self,
        embedder: GeminiEmbeddingService | None = None,
        chunker: ResumeParserAndChunker | None = None,
        llm_client: genai.Client | None = None,
    ) -> None:
        """Create the service; all collaborators are injectable for testing."""
        self._llm_client = llm_client or genai.Client(api_key=settings.gemini_api_key)
        self._embedder = embedder or GeminiEmbeddingService(client=self._llm_client)
        self._chunker = chunker or ResumeParserAndChunker()

    def ingest_resume(
        self, db: Session, resume_id: str, pdf_path: str | Path
    ) -> IngestResponse:
        """Parse, embed and store a resume, replacing any previous chunks.

        Parsing and embedding happen before the database is touched, and the
        delete + insert run in a single transaction, so a failure never leaves
        a resume half-replaced.
        """
        chunks = self._chunker.parse(pdf_path)
        vectors = self._embedder.embed_documents(
            [f"{chunk.section_name}\n{chunk.content}" for chunk in chunks]
        )
        rows = [
            ResumeChunk(
                resume_id=resume_id,
                section_name=chunk.section_name,
                content=chunk.content,
                skills=chunk.skills,
                embedding=vector,
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        try:
            db.execute(delete(ResumeChunk).where(ResumeChunk.resume_id == resume_id))
            db.add_all(rows)
            db.commit()
        except Exception:
            db.rollback()
            raise
        return IngestResponse(
            resume_id=resume_id,
            chunks_ingested=len(rows),
            sections=[chunk.section_name for chunk in chunks],
        )

    def analyze_jd(
        self, db: Session, resume_id: str, job_description: str, top_k: int = 4
    ) -> JDAnalyzeResponse:
        """Compare a stored resume with a job description.

        Raises:
            LookupError: If no chunks exist for ``resume_id``.
        """
        jd_vector = self._embedder.embed_query(job_description)
        distance = ResumeChunk.embedding.cosine_distance(jd_vector).label("distance")
        rows = db.execute(
            select(ResumeChunk, distance)
            .where(ResumeChunk.resume_id == resume_id)
            .order_by(distance)
            .limit(top_k)
        ).all()
        if not rows:
            raise LookupError(f"No resume found for resume_id '{resume_id}'.")

        sections = [
            RetrievedSection(
                section_name=chunk.section_name,
                content=chunk.content,
                skills=list(chunk.skills or []),
                similarity=round(1.0 - float(dist), 4),
            )
            for chunk, dist in rows
        ]

        resume_skills = self._all_resume_skills(db, resume_id)
        jd_skills = self._chunker.extract_skills(job_description)
        matched = sorted(jd_skills & resume_skills)
        missing = sorted(jd_skills - resume_skills)

        report = self._generate_report(job_description, sections, matched, missing)
        return JDAnalyzeResponse(
            resume_id=resume_id,
            matched_skills=matched,
            missing_skills=missing,
            retrieved_sections=sections,
            report=report,
        )

    @staticmethod
    def _all_resume_skills(db: Session, resume_id: str) -> set[str]:
        """Union of skills across every stored chunk of a resume."""
        skill_lists = db.scalars(
            select(ResumeChunk.skills).where(ResumeChunk.resume_id == resume_id)
        ).all()
        return {skill for skills in skill_lists for skill in (skills or [])}

    def _generate_report(
        self,
        job_description: str,
        sections: list[RetrievedSection],
        matched: list[str],
        missing: list[str],
    ) -> LLMGapReport:
        """Ask Gemini for a JSON gap report grounded in the retrieved context."""
        excerpts = "\n\n".join(
            f"[{s.section_name} | similarity {s.similarity}]\n{s.content}"
            for s in sections
        )
        prompt = _PROMPT_TEMPLATE.format(
            job_description=job_description,
            excerpts=excerpts,
            matched=", ".join(matched) or "none",
            missing=", ".join(missing) or "none",
        )
        response = self._llm_client.models.generate_content(
            model=settings.generation_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=LLMGapReport,
                temperature=0.2,
            ),
        )
        if isinstance(response.parsed, LLMGapReport):
            return response.parsed
        return LLMGapReport.model_validate_json(response.text)

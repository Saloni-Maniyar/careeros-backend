"""Pydantic v2 schemas for the resume-to-JD matching endpoints."""

from pydantic import BaseModel, Field


class IngestResponse(BaseModel):
    """Result of ingesting a resume PDF."""

    resume_id: str
    chunks_ingested: int = Field(ge=0)
    sections: list[str]


class JDAnalyzeRequest(BaseModel):
    """Request body for analysing a resume against a job description."""

    resume_id: str = Field(min_length=1, max_length=128)
    job_description: str = Field(min_length=20)
    top_k: int = Field(default=4, ge=1, le=10)


class RetrievedSection(BaseModel):
    """A resume chunk retrieved by semantic similarity to the JD."""

    section_name: str
    content: str
    skills: list[str]
    similarity: float = Field(description="Cosine similarity in [-1, 1].")


class LLMGapReport(BaseModel):
    """Structured report produced by the generation model."""

    overall_fit_summary: str = Field(
        description="Two to three sentence assessment of resume-to-JD fit."
    )
    match_score: int = Field(
        ge=0, le=100, description="Overall fit score from 0 to 100."
    )
    strengths: list[str] = Field(
        description="Resume strengths relevant to the JD, grounded in the context."
    )
    gaps: list[str] = Field(
        description="Requirements in the JD not supported by the resume."
    )
    recommendations: list[str] = Field(
        description="Concrete, actionable steps to close the gaps."
    )


class JDAnalyzeResponse(BaseModel):
    """Full response for a JD analysis request."""

    resume_id: str
    matched_skills: list[str]
    missing_skills: list[str]
    retrieved_sections: list[RetrievedSection]
    report: LLMGapReport

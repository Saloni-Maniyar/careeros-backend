"""Offline unit tests: no network, database or Gemini calls."""

import math
from unittest.mock import MagicMock, patch

import pytest

from app.services.chunker import ParsedChunk, ResumeParserAndChunker
from app.services.embedder import GeminiEmbeddingService

SAMPLE_RESUME = """Jane Doe
jane@example.com

SUMMARY
Backend engineer who loves building APIs.

TECHNICAL SKILLS
Python, FastAPI, PostgreSQL, Docker, C++, Node.js

EXPERIENCE
Built REST API services with FastAPI and deployed on AWS.

PROJECTS
CareerOS: RAG pipeline using pgvector and embeddings.

EDUCATION
B.Tech in Computer Science
"""


@pytest.fixture
def chunker() -> ResumeParserAndChunker:
    return ResumeParserAndChunker()


def test_split_sections_finds_all_headers(chunker: ResumeParserAndChunker) -> None:
    sections = chunker.split_sections(SAMPLE_RESUME)

    assert list(sections) == [
        "SUMMARY",
        "TECHNICAL SKILLS",
        "EXPERIENCE",
        "PROJECTS",
        "EDUCATION",
    ]
    assert "Jane Doe" not in "".join(sections.values())
    assert sections["EDUCATION"] == "B.Tech in Computer Science"


def test_split_sections_falls_back_without_headers(
    chunker: ResumeParserAndChunker,
) -> None:
    assert chunker.split_sections("just some plain text") == {
        "FULL_TEXT": "just some plain text"
    }


def test_extract_skills_returns_set_of_known_skills(
    chunker: ResumeParserAndChunker,
) -> None:
    skills = chunker.extract_skills(
        "Python, FastAPI, PostgreSQL, C++, Node.js and CI/CD with Docker."
    )

    assert isinstance(skills, set)
    assert skills == {
        "python", "fastapi", "postgresql", "c++", "node.js", "ci cd", "docker",
    }


def test_extract_skills_requires_whole_token_match(
    chunker: ResumeParserAndChunker,
) -> None:
    assert chunker.extract_skills("Experienced with JavaScript") == {"javascript"}


def test_chunk_text_attaches_skills_per_section(
    chunker: ResumeParserAndChunker,
) -> None:
    chunks = chunker.chunk_text(SAMPLE_RESUME)
    by_section = {chunk.section_name: chunk for chunk in chunks}

    assert all(isinstance(chunk, ParsedChunk) for chunk in chunks)
    assert by_section["TECHNICAL SKILLS"].skills == [
        "c++", "docker", "fastapi", "node.js", "postgresql", "python",
    ]
    assert by_section["EDUCATION"].skills == []


def test_long_sections_are_split(chunker: ResumeParserAndChunker) -> None:
    small = ResumeParserAndChunker(max_chunk_chars=50)
    text = "EXPERIENCE\n" + "\n".join(f"Built python service number {i}" for i in range(10))

    chunks = small.chunk_text(text)

    assert len(chunks) > 1
    assert {chunk.section_name for chunk in chunks} == {"EXPERIENCE"}


def test_parse_reads_pdf_with_pypdf_mock(chunker: ResumeParserAndChunker) -> None:
    page = MagicMock()
    page.extract_text.return_value = SAMPLE_RESUME
    with patch("app.services.chunker.PdfReader") as reader_cls:
        reader_cls.return_value.pages = [page]
        chunks = chunker.parse("resume.pdf")

    assert [c.section_name for c in chunks][0] == "SUMMARY"
    reader_cls.assert_called_once_with("resume.pdf")


def test_parse_rejects_pdf_without_text(chunker: ResumeParserAndChunker) -> None:
    page = MagicMock()
    page.extract_text.return_value = ""
    with patch("app.services.chunker.PdfReader") as reader_cls:
        reader_cls.return_value.pages = [page]
        with pytest.raises(ValueError):
            chunker.parse("scanned.pdf")


def test_l2_normalize_produces_unit_vector() -> None:
    result = GeminiEmbeddingService.l2_normalize([3.0, 4.0])

    assert result == pytest.approx([0.6, 0.8])
    assert math.sqrt(sum(v * v for v in result)) == pytest.approx(1.0)


def test_l2_normalize_leaves_zero_vector_unchanged() -> None:
    assert GeminiEmbeddingService.l2_normalize([0.0, 0.0]) == [0.0, 0.0]


def test_embed_query_uses_query_task_and_normalizes() -> None:
    client = MagicMock()
    client.models.embed_content.return_value.embeddings = [MagicMock(values=[3.0, 4.0])]
    service = GeminiEmbeddingService(client=client, model="m", dimensions=2)

    vector = service.embed_query("python developer")

    assert vector == pytest.approx([0.6, 0.8])
    kwargs = client.models.embed_content.call_args.kwargs
    assert kwargs["model"] == "m"
    assert kwargs["config"].task_type == "RETRIEVAL_QUERY"
    assert kwargs["config"].output_dimensionality == 2


def test_embed_documents_uses_document_task() -> None:
    client = MagicMock()
    client.models.embed_content.return_value.embeddings = [
        MagicMock(values=[1.0, 0.0]),
        MagicMock(values=[0.0, 2.0]),
    ]
    service = GeminiEmbeddingService(client=client, model="m", dimensions=2)

    vectors = service.embed_documents(["a", "b"])

    assert vectors == [[1.0, 0.0], [0.0, 1.0]]
    config = client.models.embed_content.call_args.kwargs["config"]
    assert config.task_type == "RETRIEVAL_DOCUMENT"


def test_embed_documents_empty_makes_no_api_call() -> None:
    client = MagicMock()
    service = GeminiEmbeddingService(client=client, model="m", dimensions=2)

    assert service.embed_documents([]) == []
    client.models.embed_content.assert_not_called()

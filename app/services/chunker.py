"""PDF resume parsing, section-aware chunking and skill extraction."""

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from pypdf import PdfReader

DEFAULT_SKILLS: frozenset[str] = frozenset(
    {
        # Languages
        "python", "java", "javascript", "typescript", "c", "c++", "c#", "go",
        "rust", "kotlin", "swift", "php", "ruby", "scala", "r", "sql", "bash",
        "html", "css", "dart", "matlab",
        # Backend / frameworks
        "fastapi", "flask", "django", "spring boot", "node.js", "express",
        "express.js", "nestjs", "graphql", "rest", "rest api", "grpc",
        "microservices", "sqlalchemy", "pydantic", "celery",
        # Frontend
        "react", "react.js", "next.js", "vue", "angular", "redux", "tailwind css",
        # Data / ML
        "pandas", "numpy", "scikit learn", "tensorflow", "pytorch", "keras",
        "machine learning", "deep learning", "nlp", "computer vision",
        "data analysis", "data engineering", "spark", "airflow", "tableau",
        "power bi", "rag", "llm", "langchain", "embeddings", "vector database",
        "prompt engineering",
        # Databases
        "postgresql", "mysql", "mongodb", "redis", "sqlite", "pgvector",
        "elasticsearch", "dynamodb", "firebase", "neon",
        # Cloud / DevOps
        "aws", "azure", "gcp", "docker", "kubernetes", "terraform", "jenkins",
        "github actions", "ci cd", "linux", "nginx", "git", "github",
        "prometheus", "grafana",
        # Practices
        "agile", "scrum", "unit testing", "pytest", "tdd", "system design",
        "oop", "data structures", "algorithms", "jira",
    }
)

SECTION_ALIASES: dict[str, str] = {
    "SUMMARY": "SUMMARY",
    "PROFESSIONAL SUMMARY": "SUMMARY",
    "OBJECTIVE": "SUMMARY",
    "TECHNICAL SKILLS": "TECHNICAL SKILLS",
    "SKILLS": "TECHNICAL SKILLS",
    "EXPERIENCE": "EXPERIENCE",
    "WORK EXPERIENCE": "EXPERIENCE",
    "PROFESSIONAL EXPERIENCE": "EXPERIENCE",
    "PROJECTS": "PROJECTS",
    "PERSONAL PROJECTS": "PROJECTS",
    "EDUCATION": "EDUCATION",
}

FALLBACK_SECTION = "FULL_TEXT"
_SEPARATORS = re.compile(r"[\-/,()|:;\[\]{}•·●▪*\"'!?]")
_TOKEN = re.compile(r"[a-z0-9+#.]+")
_MAX_SKILL_WORDS = 3


@dataclass(frozen=True)
class ParsedChunk:
    """A contiguous piece of a resume belonging to a single section."""

    section_name: str
    content: str
    skills: list[str] = field(default_factory=list)


class ResumeParserAndChunker:
    """Parses resume PDFs into section-level chunks annotated with skills."""

    def __init__(
        self,
        skill_vocabulary: Iterable[str] | None = None,
        max_chunk_chars: int = 2000,
    ) -> None:
        """Create a parser.

        Args:
            skill_vocabulary: Skills to detect. Defaults to ``DEFAULT_SKILLS``.
            max_chunk_chars: Sections longer than this are split on line
                boundaries so they fit comfortably in the embedding model.
        """
        vocabulary = DEFAULT_SKILLS if skill_vocabulary is None else skill_vocabulary
        self._skills_by_key: dict[str, str] = {
            self._normalize(skill): skill.lower() for skill in vocabulary
        }
        self._max_chunk_chars = max_chunk_chars

    @staticmethod
    def _normalize(text: str) -> str:
        """Lower-case ``text`` and collapse separators into single spaces."""
        return " ".join(_SEPARATORS.sub(" ", text.lower()).split())

    @classmethod
    def _tokens(cls, text: str) -> list[str]:
        """Tokenise ``text`` keeping symbols used in skills (``c++``, ``node.js``)."""
        tokens = (t.strip(".") for t in _TOKEN.findall(cls._normalize(text)))
        return [token for token in tokens if token]

    def extract_text(self, pdf_path: str | Path) -> str:
        """Extract plain text from every page of a PDF."""
        reader = PdfReader(str(pdf_path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n".join(pages).strip()

    def extract_skills(self, text: str) -> set[str]:
        """Return the vocabulary skills mentioned in ``text``.

        Uses n-gram candidates intersected with the vocabulary, so matching
        is exact on whole tokens (``java`` never matches ``javascript``).
        """
        tokens = self._tokens(text)
        candidates: set[str] = set()
        for size in range(1, _MAX_SKILL_WORDS + 1):
            for start in range(len(tokens) - size + 1):
                candidates.add(" ".join(tokens[start : start + size]))
        known = self._skills_by_key.keys() & candidates
        return {self._skills_by_key[key] for key in known}

    def split_sections(self, text: str) -> dict[str, str]:
        """Split resume text into ``{canonical_header: body}``.

        Text before the first recognised header (name/contact details) is
        discarded. If no header is found, the whole text is returned under
        ``FULL_TEXT``.
        """
        sections: dict[str, list[str]] = {}
        current: str | None = None
        for line in text.splitlines():
            header = self._match_header(line)
            if header is not None:
                current = header
                sections.setdefault(current, [])
            elif current is not None:
                sections[current].append(line)

        bodies = {
            name: "\n".join(lines).strip() for name, lines in sections.items()
        }
        bodies = {name: body for name, body in bodies.items() if body}
        if not bodies and text.strip():
            return {FALLBACK_SECTION: text.strip()}
        return bodies

    @staticmethod
    def _match_header(line: str) -> str | None:
        """Return the canonical section name if ``line`` is a header."""
        candidate = " ".join(line.strip().rstrip(":").upper().split())
        return SECTION_ALIASES.get(candidate)

    def _split_long(self, body: str) -> list[str]:
        """Split ``body`` into parts of at most ``max_chunk_chars`` characters."""
        if len(body) <= self._max_chunk_chars:
            return [body]
        parts: list[str] = []
        buffer: list[str] = []
        size = 0
        for line in body.splitlines():
            if buffer and size + len(line) + 1 > self._max_chunk_chars:
                parts.append("\n".join(buffer).strip())
                buffer, size = [], 0
            buffer.append(line)
            size += len(line) + 1
        if buffer:
            parts.append("\n".join(buffer).strip())
        return [part for part in parts if part]

    def chunk_text(self, text: str) -> list[ParsedChunk]:
        """Turn resume text into skill-annotated :class:`ParsedChunk` objects."""
        chunks: list[ParsedChunk] = []
        for name, body in self.split_sections(text).items():
            for part in self._split_long(body):
                skills = sorted(self.extract_skills(part))
                chunks.append(ParsedChunk(name, part, skills))
        return chunks

    def parse(self, pdf_path: str | Path) -> list[ParsedChunk]:
        """Parse a PDF resume into chunks.

        Raises:
            ValueError: If no text can be extracted (e.g. a scanned PDF).
        """
        text = self.extract_text(pdf_path)
        if not text:
            raise ValueError("No extractable text found in the PDF.")
        return self.chunk_text(text)

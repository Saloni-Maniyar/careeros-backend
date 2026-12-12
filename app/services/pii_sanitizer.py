import re


class PIISanitizer:
    """Masks phone numbers, emails, and profile URLs before external AI calls."""

    PHONE_PATTERN = re.compile(
        r"(\+?\d{1,3}[\s.-]?)?(\(?\d{3,5}\)?[\s.-]?)?\d{3,5}[\s.-]?\d{4,5}"
    )
    EMAIL_PATTERN = re.compile(
        r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"
    )
    URL_PATTERN = re.compile(
        r"https?://\S+|www\.\S+|linkedin\.com/\S+|github\.com/\S+"
    )

    @classmethod
    def redact(cls, text: str) -> str:
        text = cls.EMAIL_PATTERN.sub("[EMAIL_REDACTED]", text)
        text = cls.PHONE_PATTERN.sub("[PHONE_REDACTED]", text)
        text = cls.URL_PATTERN.sub("[LINK_REDACTED]", text)
        return text.strip()
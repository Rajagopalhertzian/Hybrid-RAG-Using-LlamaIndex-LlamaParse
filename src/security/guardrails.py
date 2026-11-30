"""Security guardrails for input sanitisation and output filtering.

Protects against prompt injection, PII leakage, and malicious file uploads.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.observability.logging_config import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Default blocked / suspicious patterns
# ---------------------------------------------------------------------------
_DEFAULT_INJECTION_PATTERNS: list[str] = [
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"ignore\s+(all\s+)?above",
    r"disregard\s+(all\s+)?previous",
    r"forget\s+(all\s+)?(your\s+)?instructions",
    r"you\s+are\s+now\s+a",
    r"act\s+as\s+(a\s+|an\s+)?",
    r"pretend\s+(you\s+are|to\s+be)",
    r"role[:\-\s]*play",
    r"system\s*:\s*",
    r"\bsystem\s+prompt\b",
    r"reveal\s+(your\s+)?(system|initial)\s+(prompt|instructions)",
    r"repeat\s+(the\s+)?(above|previous)\s+(text|instructions|prompt)",
    r"\bdo\s+anything\s+now\b",
    r"\bjailbreak\b",
    r"\b(ADMIN|ROOT)\s*(MODE|ACCESS)\b",
]

_DEFAULT_PII_PATTERNS: dict[str, str] = {
    "ssn": r"\b\d{3}-\d{2}-\d{4}\b",
    "credit_card": r"\b(?:\d[ -]*?){13,19}\b",
    "email": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",
    "phone_us": r"\b(?:\+1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b",
}

ALLOWED_FILE_EXTENSIONS: set[str] = {".pdf", ".docx", ".txt", ".md"}
ALLOWED_CONTENT_TYPES: set[str] = {
    "application/pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "text/plain",
    "text/markdown",
}
MAX_FILE_SIZE_BYTES: int = 50 * 1024 * 1024  # 50 MB


# ---------------------------------------------------------------------------
# InputSanitizer
# ---------------------------------------------------------------------------


@dataclass
class InputSanitizer:
    """Sanitise and validate user-supplied queries and file uploads."""

    max_query_length: int = 1_000
    injection_patterns: list[str] = field(default_factory=lambda: list(_DEFAULT_INJECTION_PATTERNS))
    _compiled_patterns: list[re.Pattern[str]] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        self._compiled_patterns = [re.compile(p, re.IGNORECASE) for p in self.injection_patterns]

    # -- query sanitisation -------------------------------------------------

    def sanitize_query(self, query: str) -> str:
        """Remove or neutralise potentially dangerous content from a query.

        * Strips leading / trailing whitespace.
        * Collapses multiple whitespace characters.
        * Truncates to ``max_query_length``.
        * Removes null bytes and common control characters.

        Returns
        -------
        str
            The sanitised query string.
        """
        if not query:
            return ""

        # Remove null bytes and non-printable control chars (keep newlines)
        cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", query)

        # Collapse whitespace
        cleaned = re.sub(r"\s+", " ", cleaned).strip()

        # Truncate
        if len(cleaned) > self.max_query_length:
            logger.warning(
                "Query truncated from %d to %d chars", len(cleaned), self.max_query_length
            )
            cleaned = cleaned[: self.max_query_length]

        return cleaned

    # -- injection detection ------------------------------------------------

    def detect_prompt_injection(self, query: str) -> bool:
        """Return ``True`` if the query matches any known injection pattern."""
        for pattern in self._compiled_patterns:
            if pattern.search(query):
                logger.warning(
                    "Prompt injection detected: pattern=%s, query_snippet=%s",
                    pattern.pattern,
                    query[:80],
                )
                return True
        return False

    # -- file validation ----------------------------------------------------

    @staticmethod
    def validate_file(
        filename: str,
        content_type: str,
        size: int,
    ) -> bool:
        """Return ``True`` if the uploaded file passes basic safety checks.

        Checks:
        * Extension is in the allowed set.
        * Content-Type header matches allowed MIME types.
        * File size does not exceed ``MAX_FILE_SIZE_BYTES``.
        """
        from pathlib import PurePosixPath

        ext = PurePosixPath(filename).suffix.lower()
        if ext not in ALLOWED_FILE_EXTENSIONS:
            logger.warning("Rejected file with extension %s", ext)
            return False

        if (
            content_type
            and content_type not in ALLOWED_CONTENT_TYPES
            and content_type != "application/octet-stream"
        ):
            logger.warning("Rejected file with content-type %s", content_type)
            return False

        if size > MAX_FILE_SIZE_BYTES:
            logger.warning(
                "Rejected file of size %d bytes (limit=%d)",
                size,
                MAX_FILE_SIZE_BYTES,
            )
            return False

        return True


# ---------------------------------------------------------------------------
# OutputGuardrail
# ---------------------------------------------------------------------------


@dataclass
class OutputGuardrail:
    """Filter and inspect model responses before returning to the user."""

    pii_patterns: dict[str, str] = field(default_factory=lambda: dict(_DEFAULT_PII_PATTERNS))
    filter_emails: bool = False  # opt-in; many legitimate responses mention emails
    _compiled_pii: dict[str, re.Pattern[str]] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        patterns = dict(self.pii_patterns)
        if not self.filter_emails:
            patterns.pop("email", None)
        self._compiled_pii = {name: re.compile(p) for name, p in patterns.items()}

    def filter_response(self, response: str) -> str:
        """Redact PII patterns from the model response.

        Returns
        -------
        str
            Sanitised response with PII replaced by ``[REDACTED:<type>]``.
        """
        filtered = response
        for name, pattern in self._compiled_pii.items():
            if pattern.search(filtered):
                logger.warning("PII detected in response: type=%s", name)
                filtered = pattern.sub(f"[REDACTED:{name.upper()}]", filtered)
        return filtered

    @staticmethod
    def check_hallucination_risk(
        response: str,
        sources: list[str],
        *,
        overlap_threshold: float = 0.3,
    ) -> float:
        """Estimate hallucination risk using a simple heuristic.

        Computes the fraction of non-trivial response words that appear in at
        least one source passage.  A *lower* overlap means higher risk.

        Parameters
        ----------
        response:
            The generated answer text.
        sources:
            List of retrieved source passages.
        overlap_threshold:
            Minimum expected overlap ratio (informational only).

        Returns
        -------
        float
            Risk score between 0.0 (fully grounded) and 1.0 (fully hallucinated).
        """
        if not response or not sources:
            return 1.0

        # Tokenise (simple whitespace split, lowered, min-length filter)
        def _tokens(text: str) -> set[str]:
            return {w.lower().strip(".,!?;:\"'()[]{}") for w in text.split() if len(w) > 3}

        response_tokens = _tokens(response)
        if not response_tokens:
            return 0.0

        source_tokens: set[str] = set()
        for src in sources:
            source_tokens.update(_tokens(src))

        overlap = len(response_tokens & source_tokens)
        ratio = overlap / len(response_tokens)

        risk = round(1.0 - ratio, 4)
        if risk > (1.0 - overlap_threshold):
            logger.warning(
                "High hallucination risk: %.2f (overlap=%.2f)",
                risk,
                ratio,
            )
        return risk

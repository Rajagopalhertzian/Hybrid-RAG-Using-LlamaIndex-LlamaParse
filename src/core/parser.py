"""Document parser module using LlamaCloud Parse v2 and local fallback parsers.

Supports PDF (via LlamaCloud v2 async Parse API), plain-text / Markdown
(direct UTF-8 read), and DOCX (python-docx) with retry logic and structured logging.
"""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from llama_cloud.client import AsyncLlamaCloud
from llama_index.core.schema import Document
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from src.core.config import get_settings

logger = logging.getLogger(__name__)

# File-type constants
_PDF_EXTENSIONS = {".pdf"}
_TEXT_EXTENSIONS = {".txt", ".md", ".markdown"}
_DOCX_EXTENSIONS = {".docx"}

_PARSE_POLL_INTERVAL_SECONDS = 1.0
_PARSE_TIMEOUT_SECONDS = 180.0


class DocumentParser:
    """Async document parser that routes files to the appropriate backend.

    Attributes:
        settings: Application settings instance.
    """

    def __init__(self) -> None:
        self.settings = get_settings()
        self._llama_client: AsyncLlamaCloud | None = None

    # ------------------------------------------------------------------
    # LlamaCloud v2 client (lazy-initialised)
    # ------------------------------------------------------------------

    def _get_llama_client(self) -> AsyncLlamaCloud:
        """Return a lazily-initialised :class:`AsyncLlamaCloud` v2 client."""
        if self._llama_client is None:
            if not self.settings.LLAMA_CLOUD_API_KEY:
                raise RuntimeError("LLAMA_CLOUD_API_KEY is not configured.")
            self._llama_client = AsyncLlamaCloud(
                token=self.settings.LLAMA_CLOUD_API_KEY,
            )
        return self._llama_client

    # ------------------------------------------------------------------
    # PDF parsing (LlamaCloud Parse v2 API)
    # ------------------------------------------------------------------

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        retry=retry_if_exception_type((ConnectionError, TimeoutError)),
        reraise=True,
    )
    async def parse_pdf(
        self,
        file_path: str,
        metadata: dict[str, Any] | None = None,
    ) -> list[Document]:
        """Parse a PDF file using LlamaCloud v2 Parse API and return Documents.

        Args:
            file_path: Absolute or relative path to the PDF file.
            metadata: Additional metadata to attach to every document.

        Returns:
            A list of :class:`Document` objects with enriched metadata
            (source filename, page number, parse timestamp).

        Raises:
            FileNotFoundError: If *file_path* does not exist.
            RuntimeError: If LlamaCloud parsing fails or times out.
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF file not found: {file_path}")

        start = time.perf_counter()
        logger.info("Parsing PDF via LlamaCloud v2: %s", path.name)

        client = self._get_llama_client()
        try:
            with path.open("rb") as fh:
                uploaded = await client.files.upload_file(upload_file=fh)

            job = await client.v_2.parse_file(
                file_id=uploaded.id,
                tier=self.settings.LLAMAPARSE_TIER,  # type: ignore[arg-type]
                version="latest",
            )

            deadline = time.monotonic() + _PARSE_TIMEOUT_SECONDS
            result = None
            while time.monotonic() < deadline:
                result = await client.v_2.get_parse_job(
                    job.id,
                    expand=["markdown"],
                )
                status_val = str(getattr(result.job.status, "value", result.job.status)).upper()
                if status_val in ("COMPLETED", "SUCCESS"):
                    break
                if status_val in ("FAILED", "ERROR", "CANCELLED"):
                    err_msg = getattr(result.job, "error_message", None) or status_val
                    raise RuntimeError(f"LlamaCloud parse job failed: {err_msg}")
                await asyncio.sleep(_PARSE_POLL_INTERVAL_SECONDS)
            else:
                raise TimeoutError(
                    f"LlamaCloud parse job {job.id} timed out after {_PARSE_TIMEOUT_SECONDS}s"
                )
        except (ConnectionError, TimeoutError):
            raise
        except Exception as exc:
            logger.error("LlamaCloud v2 parse failed for %s: %s", path.name, exc)
            raise RuntimeError(f"LlamaCloud parse failed for {path.name}: {exc}") from exc

        base_meta: dict[str, Any] = {
            "source": path.name,
            "file_type": "pdf",
            "parse_timestamp": datetime.now(timezone.utc).isoformat(),
        }
        if metadata:
            base_meta.update(metadata)

        documents: list[Document] = []
        pages = result.markdown.pages if (result and result.markdown) else []
        for idx, page in enumerate(pages, start=1):
            if getattr(page, "success", True) and page.markdown:
                page_num = getattr(page, "page_number", idx) or idx
                doc_meta = {**base_meta, "page_number": page_num}
                documents.append(Document(text=page.markdown, metadata=doc_meta))

        if not documents:
            raise RuntimeError(f"LlamaCloud returned no parsed pages for {path.name}")

        elapsed = time.perf_counter() - start
        logger.info(
            "Parsed %d pages from %s in %.2fs",
            len(documents),
            path.name,
            elapsed,
        )
        return documents

    # ------------------------------------------------------------------
    # Plain-text / Markdown parsing
    # ------------------------------------------------------------------

    async def _parse_text(
        self,
        file_path: str,
        metadata: dict[str, Any] | None = None,
    ) -> list[Document]:
        """Read a plain-text or Markdown file and wrap it in a Document."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Text file not found: {file_path}")

        text = path.read_text(encoding="utf-8", errors="replace")
        base_meta: dict[str, Any] = {
            "source": path.name,
            "file_type": path.suffix.lstrip("."),
            "page_number": 1,
            "parse_timestamp": datetime.now(timezone.utc).isoformat(),
        }
        if metadata:
            base_meta.update(metadata)

        logger.info("Parsed text file: %s (%d chars)", path.name, len(text))
        return [Document(text=text, metadata=base_meta)]

    # ------------------------------------------------------------------
    # DOCX parsing
    # ------------------------------------------------------------------

    async def _parse_docx(
        self,
        file_path: str,
        metadata: dict[str, Any] | None = None,
    ) -> list[Document]:
        """Parse a DOCX file using *python-docx*."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"DOCX file not found: {file_path}")

        try:
            import docx  # python-docx
        except ImportError as exc:
            raise ImportError(
                "python-docx is required for DOCX parsing. Install it with: pip install python-docx"
            ) from exc

        start = time.perf_counter()
        doc = docx.Document(str(path))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        full_text = "\n\n".join(paragraphs)

        base_meta: dict[str, Any] = {
            "source": path.name,
            "file_type": "docx",
            "page_number": 1,
            "parse_timestamp": datetime.now(timezone.utc).isoformat(),
        }
        if metadata:
            base_meta.update(metadata)

        elapsed = time.perf_counter() - start
        logger.info(
            "Parsed DOCX %s (%d paragraphs) in %.2fs",
            path.name,
            len(paragraphs),
            elapsed,
        )
        return [Document(text=full_text, metadata=base_meta)]

    # ------------------------------------------------------------------
    # Unified router
    # ------------------------------------------------------------------

    async def parse_file(
        self,
        file_path: str,
        file_type: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> list[Document]:
        """Parse a file by routing to the appropriate backend."""
        path = Path(file_path)
        ext = f".{file_type.lower()}" if file_type else path.suffix.lower()

        if ext in _PDF_EXTENSIONS:
            return await self.parse_pdf(file_path, metadata)
        if ext in _TEXT_EXTENSIONS:
            return await self._parse_text(file_path, metadata)
        if ext in _DOCX_EXTENSIONS:
            return await self._parse_docx(file_path, metadata)

        raise ValueError(
            f"Unsupported file type '{ext}' for file: {file_path}. "
            f"Supported types: {_PDF_EXTENSIONS | _TEXT_EXTENSIONS | _DOCX_EXTENSIONS}"
        )

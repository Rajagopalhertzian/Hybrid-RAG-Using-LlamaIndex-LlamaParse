"""Structured logging configuration for the RAG Document QA platform.

Provides JSON-structured logging with request context propagation,
per-module log levels, and configurable formatters for console and file output.
"""

from __future__ import annotations

import logging
import logging.config
from contextvars import ContextVar
from typing import Any, ClassVar

# ---------------------------------------------------------------------------
# Context variables – set per-request by middleware / task workers
# ---------------------------------------------------------------------------
request_id_ctx: ContextVar[str] = ContextVar("request_id", default="-")
tenant_id_ctx: ContextVar[str] = ContextVar("tenant_id", default="-")

# ---------------------------------------------------------------------------
# Custom JSON formatter
# ---------------------------------------------------------------------------


class JSONFormatter(logging.Formatter):
    """Emit log records as single-line JSON objects."""

    def format(self, record: logging.LogRecord) -> str:
        import json
        from datetime import datetime, timezone

        log_entry: dict[str, Any] = {
            "timestamp": datetime.now(tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
            "request_id": request_id_ctx.get("-"),
            "tenant_id": tenant_id_ctx.get("-"),
        }

        if record.exc_info and record.exc_info[1]:
            log_entry["exception"] = self.formatException(record.exc_info)

        # Merge any extra fields attached via `logging.info("…", extra={…})`
        for key in ("extra_data", "duration_ms", "status_code", "method", "path"):
            value = getattr(record, key, None)
            if value is not None:
                log_entry[key] = value

        return json.dumps(log_entry, default=str)


class ConsoleFormatter(logging.Formatter):
    """Human-readable coloured formatter for local development."""

    COLOURS: ClassVar[dict[str, str]] = {
        "DEBUG": "\033[36m",  # Cyan
        "INFO": "\033[32m",  # Green
        "WARNING": "\033[33m",  # Yellow
        "ERROR": "\033[31m",  # Red
        "CRITICAL": "\033[1;31m",  # Bold Red
    }
    RESET = "\033[0m"

    def format(self, record: logging.LogRecord) -> str:
        colour = self.COLOURS.get(record.levelname, self.RESET)
        req = request_id_ctx.get("-")
        tenant = tenant_id_ctx.get("-")
        prefix = f"{colour}{record.levelname:8s}{self.RESET}"
        ctx = f"[req={req} tenant={tenant}]"
        msg = record.getMessage()
        base = f"{prefix} {ctx} {record.name} - {msg}"
        if record.exc_info and record.exc_info[1]:
            base += "\n" + self.formatException(record.exc_info)
        return base


# ---------------------------------------------------------------------------
# Public setup function
# ---------------------------------------------------------------------------

_LOGGING_CONFIGURED = False


def setup_logging(
    log_level: str = "INFO",
    *,
    json_output: bool = True,
    log_file: str | None = None,
    per_module_levels: dict[str, str] | None = None,
) -> None:
    """Configure structured logging for the entire application.

    Parameters
    ----------
    log_level:
        Default log level (DEBUG, INFO, WARNING, ERROR, CRITICAL).
    json_output:
        If ``True`` use JSON formatter, otherwise use coloured console formatter.
    log_file:
        Optional path to a log file.  When provided an additional ``FileHandler``
        is configured with the JSON formatter.
    per_module_levels:
        Mapping of logger name → level for fine-grained control, e.g.
        ``{"uvicorn.access": "WARNING", "httpx": "WARNING"}``.
    """
    global _LOGGING_CONFIGURED
    if _LOGGING_CONFIGURED:
        return
    _LOGGING_CONFIGURED = True

    root_level = log_level.upper()

    handlers: dict[str, dict[str, Any]] = {
        "console": {
            "class": "logging.StreamHandler",
            "stream": "ext://sys.stdout",
            "formatter": "json" if json_output else "console",
            "level": root_level,
        },
    }

    formatters: dict[str, dict[str, Any]] = {
        "json": {
            "()": f"{__name__}.JSONFormatter",
        },
        "console": {
            "()": f"{__name__}.ConsoleFormatter",
        },
    }

    if log_file:
        handlers["file"] = {
            "class": "logging.handlers.RotatingFileHandler",
            "filename": log_file,
            "maxBytes": 10_485_760,  # 10 MB
            "backupCount": 5,
            "formatter": "json",
            "level": root_level,
        }

    # Per-module loggers
    loggers: dict[str, dict[str, Any]] = {}
    default_module_levels: dict[str, str] = {
        "uvicorn": "INFO",
        "uvicorn.access": "WARNING",
        "uvicorn.error": "INFO",
        "httpx": "WARNING",
        "httpcore": "WARNING",
        "opentelemetry": "WARNING",
        "src.api": "DEBUG",
        "src.core": "DEBUG",
        "src.workers": "DEBUG",
        "src.security": "INFO",
        "src.cache": "INFO",
    }
    if per_module_levels:
        default_module_levels.update(per_module_levels)

    for module_name, level in default_module_levels.items():
        loggers[module_name] = {
            "level": level.upper(),
            "handlers": list(handlers.keys()),
            "propagate": False,
        }

    config: dict[str, Any] = {
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": formatters,
        "handlers": handlers,
        "loggers": loggers,
        "root": {
            "level": root_level,
            "handlers": list(handlers.keys()),
        },
    }

    logging.config.dictConfig(config)
    logging.getLogger(__name__).info(
        "Logging configured",
        extra={"extra_data": {"level": root_level, "json": json_output}},
    )


def get_logger(name: str) -> logging.Logger:
    """Return a named logger (convenience wrapper)."""
    return logging.getLogger(name)

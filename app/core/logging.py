import logging
import re
import sys
from contextvars import ContextVar
from typing import Any

from pythonjsonlogger.json import JsonFormatter

request_id_ctx: ContextVar[str] = ContextVar("request_id", default="-")

SENSITIVE_KEYS = {
    "password",
    "password_hash",
    "token",
    "access_token",
    "refresh_token",
    "authorization",
    "cookie",
    "secret",
    "jwt_secret_key",
    "api_key",
    "medical_history",
    "medical_history_notes",
    "raw_extracted_text",
    "allergies",
    "current_medications",
    "transcript",
    "ssn",
}

EMAIL_PATTERN = re.compile(r"([a-zA-Z0-9_.+-]+)@([a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+)")


def redact_sensitive_data(value: Any) -> Any:
    """Recursively redact sensitive keys and email PII before logging."""
    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for k, v in value.items():
            if k.lower() in SENSITIVE_KEYS:
                sanitized[k] = "[REDACTED]"
            else:
                sanitized[k] = redact_sensitive_data(v)
        return sanitized
    if isinstance(value, list):
        return [redact_sensitive_data(item) for item in value]
    if isinstance(value, str):
        return EMAIL_PATTERN.sub(r"***@\2", value)
    return value


class RequestContextAndPHIFilter(logging.Filter):
    """Inject request_id and redact PHI/secrets from log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_ctx.get()
        if isinstance(record.msg, str):
            record.msg = EMAIL_PATTERN.sub(r"***@\2", record.msg)
        if record.args:
            if isinstance(record.args, dict):
                record.args = redact_sensitive_data(record.args)
            elif isinstance(record.args, tuple):
                record.args = tuple(redact_sensitive_data(a) for a in record.args)
        for attr in list(record.__dict__.keys()):
            if attr.lower() in SENSITIVE_KEYS:
                setattr(record, attr, "[REDACTED]")
        return True


def configure_logging(log_level: str = "INFO") -> None:
    """Configure structured JSON logging with PHI redaction."""
    root_logger = logging.getLogger()
    root_logger.setLevel(log_level.upper())

    handler = logging.StreamHandler(sys.stdout)
    formatter = JsonFormatter(
        "%(asctime)s %(levelname)s %(name)s %(request_id)s %(message)s"
    )
    handler.setFormatter(formatter)
    handler.addFilter(RequestContextAndPHIFilter())

    root_logger.handlers.clear()
    root_logger.addHandler(handler)

    # Quiet noisy third-party loggers in dev
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)

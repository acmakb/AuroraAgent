"""Security utilities for filename validation, path confinement, CORS, SSRF, and Milvus filters."""

from __future__ import annotations

import ipaddress
import json
import logging
import re
from pathlib import Path
from urllib.parse import urlparse

logger = logging.getLogger(__name__)

_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")
_WINDOWS_ILLEGAL_CHARS_RE = re.compile(r'[<>:"|?*]')
_WINDOWS_RESERVED_STEMS = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}

DEFAULT_CORS_ORIGINS = [
    "http://localhost:8000",
    "http://127.0.0.1:8000",
]


def sanitize_filename(
    raw_filename: str | None,
    *,
    allowed_extensions: set[str] | None = None,
    max_length: int = 255,
) -> str:
    """Validate and normalize a flat filename, rejecting path traversal and unsafe characters."""
    if not isinstance(raw_filename, str):
        raise ValueError("文件名不能为空")

    if not raw_filename or not raw_filename.strip():
        raise ValueError("文件名不能为空")

    if raw_filename != raw_filename.strip():
        raise ValueError("文件名不能包含首尾空白字符")

    candidate = raw_filename

    if _CONTROL_CHAR_RE.search(candidate):
        raise ValueError("文件名包含非法控制字符")

    if "/" in candidate or "\\" in candidate:
        raise ValueError("文件名不能包含路径分隔符")

    if candidate in {".", ".."} or ".." in Path(candidate).parts:
        raise ValueError("文件名包含非法路径跳转字符")

    if _WINDOWS_ILLEGAL_CHARS_RE.search(candidate):
        raise ValueError("文件名包含非法字符")

    if candidate.endswith((".", " ")):
        raise ValueError("文件名不能以点或空格结尾")

    if len(candidate) > max_length or len(candidate.encode("utf-8")) > max_length:
        raise ValueError(f"文件名过长（最大 {max_length} 字节）")

    stem = Path(candidate).stem.strip().upper()
    if stem in _WINDOWS_RESERVED_STEMS:
        raise ValueError("文件名不能使用系统保留名称")

    if allowed_extensions is not None:
        normalized_allowed = {ext.lower() for ext in allowed_extensions}
        suffix = Path(candidate).suffix.lower()
        if suffix not in normalized_allowed:
            raise ValueError(f"不支持的文件扩展名: {suffix or '无扩展名'}")

    return candidate


def resolve_confined_path(base_dir: Path, filename: str) -> Path:
    """Resolve `base_dir / filename` and verify it stays strictly within `base_dir`."""
    safe_name = sanitize_filename(filename)
    base_resolved = base_dir.resolve()
    target_resolved = (base_resolved / safe_name).resolve()

    if target_resolved == base_resolved or not target_resolved.is_relative_to(base_resolved):
        raise ValueError("非法文件路径：超出允许目录范围")

    return target_resolved


def format_milvus_string_literal(value: str) -> str:
    """Safely escape a string as a double-quoted Milvus filter expression literal."""
    return json.dumps(str(value), ensure_ascii=False)


def parse_cors_origins(
    raw_origins: str | None,
    *,
    default_origins: list[str] | None = None,
) -> list[str]:
    """Parse comma-separated CORS origins with safe localhost defaults."""
    if raw_origins is None or not raw_origins.strip():
        return list(default_origins if default_origins is not None else DEFAULT_CORS_ORIGINS)

    origins: list[str] = []
    for item in raw_origins.split(","):
        cleaned = item.strip().rstrip("/")
        if cleaned and cleaned not in origins:
            origins.append(cleaned)
    return origins or list(default_origins if default_origins is not None else DEFAULT_CORS_ORIGINS)


def resolve_cors_config(
    raw_origins: str | None,
    raw_allow_credentials: str | None = None,
    *,
    strict: bool = False,
) -> tuple[list[str], bool]:
    """Resolve CORS origins and credentials while blocking insecure `*` + credentials combos."""
    origins = parse_cors_origins(raw_origins)
    allow_credentials = str(raw_allow_credentials or "false").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }

    if "*" in origins and allow_credentials:
        message = (
            "Insecure CORS configuration rejected: wildcard origin '*' cannot be combined with "
            "allow_credentials=True."
        )
        if strict:
            raise ValueError(message)
        logger.warning("%s Falling back to allow_credentials=False.", message)
        allow_credentials = False

    return origins, allow_credentials


def _is_disallowed_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        ip_obj = ip_obj.ipv4_mapped
    return (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


def is_safe_public_url(url: str) -> tuple[bool, str]:
    """Validate that a URL uses public http/https and does not target localhost or private IPs."""
    candidate = (url or "").strip()
    if not candidate:
        return False, "URL is required."

    parsed = urlparse(candidate)
    if parsed.scheme not in {"http", "https"}:
        return False, "Only http and https URLs are allowed."
    if not parsed.netloc or not parsed.hostname:
        return False, "URL must include a valid hostname."
    if parsed.username or parsed.password:
        return False, "URLs containing embedded credentials are not allowed."

    hostname = parsed.hostname.strip().lower().rstrip(".")
    if (
        hostname == "localhost"
        or hostname.endswith(".localhost")
        or hostname.endswith(".local")
        or hostname.endswith(".internal")
        or hostname == "metadata.google.internal"
    ):
        return False, "Local or internal hostnames are not allowed."

    try:
        ip_obj = ipaddress.ip_address(hostname)
    except ValueError:
        # Not an IP literal; require a plausible public domain with a dot.
        if "." not in hostname:
            return False, "Single-label internal hostnames are not allowed."
        return True, ""

    if _is_disallowed_ip(ip_obj):
        return False, "Private, loopback, or reserved IP addresses are not allowed."

    return True, ""

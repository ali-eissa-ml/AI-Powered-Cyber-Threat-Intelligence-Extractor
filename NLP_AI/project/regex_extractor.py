"""Regular-expression extraction for structured cyber indicators (with FP filters)."""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Set

# CVE: CVE-YYYY-NNNN+ (also allow lowercase cve-)
_CVE_RE = re.compile(
    r"\b(?i:cve)[\s-]?(?P<year>\d{4})[\s-]?(?P<seq>\d+)\b",
    re.IGNORECASE,
)

# IPv4 (simple, common pentest/report style)
_IPV4_RE = re.compile(
    r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"
)

# URLs (http/https)
_URL_RE = re.compile(
    r"\bhttps?://[^\s\]\)\"'>,]+",
    re.IGNORECASE,
)

# Domain-like tokens (conservative: require TLD >= 2 chars)
_DOMAIN_RE = re.compile(
    r"\b(?=[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)"
    r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+"
    r"(?:[a-z]{2,63})\b",
    re.IGNORECASE,
)

_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b", re.IGNORECASE)

# Port after IP/hostname, or explicit "port N"
_PORT_AFTER_HOST_RE = re.compile(
    r"(?:\b(?:25[0-5]|2[0-4]\d|1?\d?\d)(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){3}"
    r"|[a-z0-9][-a-z0-9.]*\.[a-z]{2,}):(\d{2,5})\b",
    re.IGNORECASE,
)
_PORT_WORD_RE = re.compile(r"\bport\s+(\d{2,5})\b", re.IGNORECASE)

# Domains often false-positive in boilerplate / examples
_DOMAIN_BLOCKLIST: Set[str] = {
    "example.com",
    "example.org",
    "example.net",
    "localhost",
    "127.0.0.1",
    "schemas.microsoft.com",
    "www.w3.org",
    "github.com",
    "google.com",
    "mozilla.org",
}

# File-extension-like TLD false positives
_FAKE_TLD_SUFFIXES: Tuple[str, ...] = (
    ".pdf",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".doc",
    ".docx",
    ".xml",
    ".json",
    ".html",
    ".css",
    ".js",
)


def _dedupe_preserve_order(items: List[str]) -> List[str]:
    seen: Set[str] = set()
    out: List[str] = []
    for x in items:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def _is_blocked_domain(domain: str) -> bool:
    d = domain.strip().lower()
    if d in _DOMAIN_BLOCKLIST:
        return True
    for suffix in _FAKE_TLD_SUFFIXES:
        if d.endswith(suffix):
            return True
    if d.count(".") < 1:
        return True
    labels = d.split(".")
    if len(labels[-1]) > 6:
        return True
    return False


def _domain_in_email(text: str, start: int, end: int) -> bool:
    for m in _EMAIL_RE.finditer(text):
        if not (end <= m.start() or start >= m.end()):
            return True
    return False


def extract_cves(text: str) -> List[str]:
    """Extract CVE identifiers and normalize to ``CVE-YYYY-NNNN`` casing."""
    found: List[str] = []
    for m in _CVE_RE.finditer(text or ""):
        year = m.group("year")
        seq = m.group("seq")
        found.append(f"CVE-{year}-{seq}")
    return _dedupe_preserve_order(found)


def extract_ips(text: str) -> List[str]:
    """Extract IPv4 addresses (skip obvious version numbers like 1.2.3.4 in prose)."""
    text = text or ""
    ips: List[str] = []
    for ip in _IPV4_RE.findall(text):
        if ip.startswith("0.") or ip.startswith("255.255.255.255"):
            continue
        ips.append(ip)
    return _dedupe_preserve_order(ips)


def extract_urls(text: str) -> List[str]:
    """Extract http/https URLs."""
    raw = [m.group(0).rstrip(").,;\"'") for m in _URL_RE.finditer(text or "")]
    return _dedupe_preserve_order(raw)


def extract_domains(text: str, *, filter_fp: bool = True) -> List[str]:
    """Extract plausible domain names with false-positive filtering."""
    text = text or ""
    urls = set(extract_urls(text))
    doms: List[str] = []
    for m in _DOMAIN_RE.finditer(text):
        d = m.group(0)
        if any(d in u for u in urls):
            continue
        if filter_fp:
            if _is_blocked_domain(d):
                continue
            if _domain_in_email(text, m.start(), m.end()):
                continue
        doms.append(d)
    return _dedupe_preserve_order(doms)


def extract_ports(text: str, *, strict: bool = True) -> List[str]:
    """Extract port numbers with context-aware rules when ``strict`` is True."""
    text = text or ""
    ports: List[str] = []
    if strict:
        for m in _PORT_AFTER_HOST_RE.finditer(text):
            p = m.group(1)
            if 0 < int(p) <= 65535:
                ports.append(p)
        for m in _PORT_WORD_RE.finditer(text):
            p = m.group(1)
            if 0 < int(p) <= 65535:
                ports.append(p)
    else:
        for m in re.finditer(r":(\d{2,5})\b", text):
            p = m.group(1)
            if 0 < int(p) <= 65535:
                ports.append(p)
    return _dedupe_preserve_order(ports)


def extract_all_structured(
    text: str,
    *,
    filter_domain_fp: bool = True,
    strict_ports: bool = True,
) -> Dict[str, List[str]]:
    """Run all regex extractors and return a structured dictionary."""
    return {
        "cve_ids": extract_cves(text),
        "ips": extract_ips(text),
        "urls": extract_urls(text),
        "domains": extract_domains(text, filter_fp=filter_domain_fp),
        "ports": extract_ports(text, strict=strict_ports),
    }

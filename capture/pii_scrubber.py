"""
capture/pii_scrubber.py — Enterprise Config-Driven PII Scrubber & Secret Redactor
==================================================================================
Day 39 / Day 74 (Phase F — Enterprise Security, Multi-Tenancy & Compliance):
Redacts sensitive PII and enterprise secrets from captured agent steps, spans,
and traces before persistence or export.

Features:
    - Secure-by-default (`enabled: true` unless explicitly disabled via
      `AGENTLENS_PII_SCRUBBING=0` or `capture.pii_scrubbing.enabled: false`)
    - Comprehensive enterprise secret patterns:
        * Private PEM keys (RSA, EC, DSA, OpenSSH, PGP)
        * Database connection URIs with embedded credentials
        * JWT Bearer tokens (RFC 7519 HS/RS/ES tokens)
        * GitHub Personal Access Tokens (`ghp_`, `gho_`, `ghu_`, `ghs_`, `ghr_`, `github_pat_`)
        * AWS Access Key IDs (`AKIA...`, `ASIA...`, etc.) & Secret Access Keys
        * Cloud & AI Provider API keys (Groq, OpenAI, Anthropic, GCP, Slack, Stripe)
    - Comprehensive domestic & international PII patterns:
        * Email addresses, credit cards, US SSNs
        * International E.164 phone numbers (8–15 digits) & North American phone numbers
        * International Tax/Financial IDs (UK NINO, India PAN, EU VAT, IBAN)
    - Custom regex allowlist (never redact matching safe values) and blocklist
      (organization-specific secret rules) via `config/config.yaml` or constructor
    - Compiled regex caching for high-throughput, low-latency agent pipelines
    - Optional spaCy NER scrubbing (`en_core_web_sm`) with graceful fallback
    - Fail-safe: scrubbing errors never crash the capture or agent pipeline
"""

from __future__ import annotations

import logging
import os
import re
from collections import Counter
from typing import Any

from config.config_loader import get
from schema.models import AgentStep, RunTrace

logger = logging.getLogger(__name__)

# Ordered enterprise secret & PII patterns (most specific / longest matches first)
DEFAULT_PII_PATTERNS: dict[str, dict[str, str]] = {
    "private_key": {
        "regex": (
            r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |ENCRYPTED |PGP )?PRIVATE KEY-----"
            r"[\s\S]*?"
            r"-----END (?:RSA |EC |DSA |OPENSSH |ENCRYPTED |PGP )?PRIVATE KEY-----"
        ),
        "replacement": "[REDACTED_PRIVATE_KEY]",
    },
    "db_connection_uri": {
        "regex": (
            r"\b(?:postgres(?:ql)?|mysql|mariadb|mongodb(?:\+srv)?|redis|rediss|amqp|amqps|mssql)"
            r"://[^/\s:@]+:[^/\s@]+@[^\s'\"<>]+"
        ),
        "replacement": "[REDACTED_DB_URI]",
    },
    "jwt_token": {
        "regex": r"(?:Bearer\s+)?\beyJ[A-Za-z0-9_-]{5,}\.eyJ[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{8,}\b",
        "replacement": "[REDACTED_JWT]",
    },
    "github_token": {
        "regex": (
            r"\b(?:ghp_[A-Za-z0-9]{20,}|gho_[A-Za-z0-9]{20,}|ghu_[A-Za-z0-9]{20,}"
            r"|ghs_[A-Za-z0-9]{20,}|ghr_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{22,})\b"
        ),
        "replacement": "[REDACTED_GITHUB_TOKEN]",
    },
    "aws_secret_key": {
        "regex": (
            r"(?i)(?:aws_secret_access_key|aws_secret_key|secret_access_key)"
            r"\s*[:=]\s*['\"]?[A-Za-z0-9/+=]{40}['\"]?"
        ),
        "replacement": "[REDACTED_AWS_SECRET_KEY]",
    },
    "aws_access_key": {
        "regex": r"\b(?:AKIA|ASIA|AIDA|AROA|AGPA|ANPA|ANVA|APKA)[0-9A-Z]{16}\b",
        "replacement": "[REDACTED_AWS_ACCESS_KEY]",
    },
    "api_key": {
        "regex": (
            r"\b(?:gsk_[a-zA-Z0-9]{16,}"
            r"|sk-(?:proj-|ant-|live-|test-)?[a-zA-Z0-9_-]{16,}"
            r"|AIza[0-9A-Za-z\-_]{35}"
            r"|xox[baprs]-[0-9A-Za-z-]{10,}"
            r"|pk_(?:live|test)_[0-9a-zA-Z]{16,}"
            r"|rk_(?:live|test)_[0-9a-zA-Z]{16,})\b"
        ),
        "replacement": "[REDACTED_API_KEY]",
    },
    "email": {
        "regex": r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+",
        "replacement": "[REDACTED_EMAIL]",
    },
    "iban": {
        "regex": (
            r"\b(?:DE|GB|FR|ES|IT|NL|BE|CH|AT|IE|SE|NO|DK|FI|PL|PT)"
            r"\d{2}(?:[\s-]?[A-Z0-9]{4}){3,7}(?:[\s-]?[A-Z0-9]{1,4})?\b"
        ),
        "replacement": "[REDACTED_IBAN]",
    },
    "credit_card": {
        "regex": r"\b(?:\d{4}[-\s]?){3}\d{4}\b",
        "replacement": "[REDACTED_CREDIT_CARD]",
    },
    "ssn": {
        "regex": r"\b\d{3}-\d{2}-\d{4}\b",
        "replacement": "[REDACTED_SSN]",
    },
    "uk_nino": {
        "regex": r"\b(?:[A-CEGHJ-PR-TW-Z]{2}|QQ)\s?\d{2}\s?\d{2}\s?\d{2}\s?[A-D]\b",
        "replacement": "[REDACTED_TAX_ID]",
    },
    "in_pan": {
        "regex": r"\b[A-Z]{5}\d{4}[A-Z]\b",
        "replacement": "[REDACTED_TAX_ID]",
    },
    "eu_vat": {
        "regex": (
            r"\b(?:DE\d{9}|FR[A-Z0-9]{2}\d{9}|GB(?:\d{9}|\d{12})"
            r"|ES[A-Z0-9]\d{7}[A-Z0-9]|IT\d{11}|NL\d{9}B\d{2})\b"
        ),
        "replacement": "[REDACTED_TAX_ID]",
    },
    "phone": {
        "regex": r"(?:\+?\d{1,3}[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]\d{3}[-.\s]\d{4}\b",
        "replacement": "[REDACTED_PHONE]",
    },
    "intl_phone": {
        "regex": r"(?<!\w)\+[1-9]\d{0,2}(?:[-.\s]\(?\d{1,8}\)?){2,5}\b|(?<!\w)\+[1-9]\d{8,14}\b",
        "replacement": "[REDACTED_PHONE]",
    },
}

_NER_LABEL_MAP: dict[str, str] = {
    "PERSON": "[REDACTED_PERSON]",
    "ORG": "[REDACTED_ORG]",
    "GPE": "[REDACTED_LOCATION]",
}

_SPACY_NLP_CACHE: Any = False  # False = uninitialized, None = unavailable
_REGEX_CACHE: dict[str, re.Pattern[str]] = {}


def _compile_cached(regex_str: str) -> re.Pattern[str]:
    """Return a cached compiled regex pattern for zero-overhead repeated instantiation."""
    compiled = _REGEX_CACHE.get(regex_str)
    if compiled is None:
        compiled = re.compile(regex_str)
        _REGEX_CACHE[regex_str] = compiled
    return compiled


def _get_spacy_nlp() -> Any:
    """
    Lazily load spaCy `en_core_web_sm` if installed.
    Returns None when spaCy or the model is not installed (graceful fallback).
    """
    global _SPACY_NLP_CACHE
    if _SPACY_NLP_CACHE is not False:
        return _SPACY_NLP_CACHE

    try:
        import spacy  # type: ignore[import-not-found]

        _SPACY_NLP_CACHE = spacy.load("en_core_web_sm")
    except Exception as exc:
        logger.debug("spaCy NER unavailable, falling back to regex-only PII scrubbing: %s", exc)
        _SPACY_NLP_CACHE = None

    return _SPACY_NLP_CACHE


def is_pii_scrubbing_enabled() -> bool:
    """
    Resolve whether PII scrubbing is enabled globally.
    Priority:
      1. `AGENTLENS_PII_SCRUBBING` environment variable ("0"/"false"/"off" disables).
      2. `capture.pii_scrubbing.enabled` in `config/config.yaml`.
      3. Secure-by-default: True (Day 74 enterprise compliance default).
    """
    env_flag = os.getenv("AGENTLENS_PII_SCRUBBING")
    if env_flag is not None:
        return env_flag.strip().lower() not in ("0", "false", "no", "off")

    pii_cfg = get("capture", "pii_scrubbing", {}) or {}
    if "enabled" in pii_cfg:
        return bool(pii_cfg["enabled"])

    return True


def _normalize_blocklist(
    blocklist: dict[str, dict[str, str]] | list[Any] | None,
) -> list[tuple[str, str, str]]:
    """
    Normalize custom blocklist config entries into (name, regex, replacement) tuples.
    Supports:
      - dict: {"internal_token": {"regex": "INT-\\d+", "replacement": "[REDACTED_INT]"}}
      - list of dicts: [{"name": "internal_token", "regex": "...", "replacement": "..."}]
      - list of regex strings: ["INTERNAL-SECRET-\\d+"]
    """
    if not blocklist:
        return []

    entries: list[tuple[str, str, str]] = []
    if isinstance(blocklist, dict):
        for name, spec in blocklist.items():
            if isinstance(spec, dict) and spec.get("regex"):
                entries.append(
                    (
                        str(name),
                        str(spec["regex"]),
                        str(spec.get("replacement", f"[REDACTED_{str(name).upper()}]")),
                    )
                )
            elif isinstance(spec, str) and spec:
                entries.append((str(name), spec, f"[REDACTED_{str(name).upper()}]"))
    elif isinstance(blocklist, list):
        for idx, item in enumerate(blocklist):
            if isinstance(item, str) and item:
                entries.append((f"custom_{idx}", item, "[REDACTED_CUSTOM]"))
            elif isinstance(item, dict) and item.get("regex"):
                name = str(item.get("name", f"custom_{idx}"))
                repl = str(item.get("replacement", f"[REDACTED_{name.upper()}]"))
                entries.append((name, str(item["regex"]), repl))
    return entries


class PIIScrubber:
    """
    Enterprise config-driven PII scrubber and secret redactor for strings,
    nested dicts/lists, AgentSteps, TraceSpans, and RunTraces.
    """

    def __init__(
        self,
        enabled: bool | None = None,
        patterns: dict[str, dict[str, str]] | None = None,
        use_spacy_ner: bool | None = None,
        allowlist: list[str] | None = None,
        blocklist: dict[str, dict[str, str]] | list[Any] | None = None,
    ) -> None:
        pii_cfg = get("capture", "pii_scrubbing", {}) or {}

        if enabled is None:
            env_flag = os.getenv("AGENTLENS_PII_SCRUBBING")
            if env_flag is not None:
                self.enabled = env_flag.strip().lower() not in ("0", "false", "no", "off")
            else:
                self.enabled = bool(pii_cfg.get("enabled", True))
        else:
            self.enabled = bool(enabled)

        if use_spacy_ner is None:
            self.use_spacy_ner = bool(pii_cfg.get("use_spacy_ner", False))
        else:
            self.use_spacy_ner = bool(use_spacy_ner)

        # Merge default enterprise patterns with config overrides unless explicitly provided
        if patterns is not None:
            raw_patterns = patterns
        else:
            include_defaults = bool(pii_cfg.get("include_defaults", True))
            cfg_patterns = pii_cfg.get("patterns") or {}
            if include_defaults:
                raw_patterns = dict(DEFAULT_PII_PATTERNS)
                if isinstance(cfg_patterns, dict):
                    raw_patterns.update(cfg_patterns)
            else:
                raw_patterns = cfg_patterns or DEFAULT_PII_PATTERNS

        # Custom allowlist patterns (preserved verbatim, never redacted)
        raw_allowlist = allowlist if allowlist is not None else pii_cfg.get("allowlist", [])
        self._allowlist_patterns: list[re.Pattern[str]] = []
        if isinstance(raw_allowlist, list):
            for entry in raw_allowlist:
                if isinstance(entry, str) and entry:
                    try:
                        self._allowlist_patterns.append(_compile_cached(entry))
                    except re.error as exc:
                        logger.warning("Invalid PII allowlist regex '%s': %s", entry, exc)

        # Compile custom blocklist patterns first so org-specific tags take precedence
        raw_blocklist = blocklist if blocklist is not None else pii_cfg.get("blocklist", [])
        self._compiled_patterns: list[tuple[str, re.Pattern[str], str]] = []

        for name, regex_str, replacement in _normalize_blocklist(raw_blocklist):
            try:
                self._compiled_patterns.append((name, _compile_cached(regex_str), replacement))
            except re.error as exc:
                logger.warning("Invalid PII blocklist regex for '%s': %s", name, exc)

        # Compile standard enterprise patterns
        for name, spec in raw_patterns.items():
            if not isinstance(spec, dict):
                continue
            regex_str = spec.get("regex", "")
            replacement = spec.get("replacement", f"[REDACTED_{name.upper()}]")
            if regex_str:
                try:
                    self._compiled_patterns.append((name, _compile_cached(regex_str), replacement))
                except re.error as exc:
                    logger.warning("Invalid PII regex for '%s': %s", name, exc)

        self._redaction_counts: Counter[str] = Counter()

    def get_redaction_stats(self) -> dict[str, int]:
        """Return a snapshot of redaction counts grouped by pattern name."""
        return dict(self._redaction_counts)

    def reset_redaction_stats(self) -> None:
        """Reset accumulated redaction counters."""
        self._redaction_counts.clear()

    def _protect_allowlist(self, text: str) -> tuple[str, list[tuple[str, str]]]:
        """Temporarily replace allowlisted matches with unique placeholders."""
        if not self._allowlist_patterns:
            return text, []

        placeholders: list[tuple[str, str]] = []
        protected = text
        for pattern in self._allowlist_patterns:

            def _stash(match: re.Match[str]) -> str:
                token = f"__AL_ALLOW_{len(placeholders)}__"
                placeholders.append((token, match.group(0)))
                return token

            protected = pattern.sub(_stash, protected)

        return protected, placeholders

    @staticmethod
    def _restore_allowlist(text: str, placeholders: list[tuple[str, str]]) -> str:
        """Restore allowlisted substrings verbatim after redaction completes."""
        if not placeholders:
            return text
        restored = text
        for token, original in reversed(placeholders):
            restored = restored.replace(token, original)
        return restored

    def scrub_text(self, text: str) -> str:
        """
        Redact PII and secrets from a string if scrubbing is enabled.
        Never raises an exception — returns original text on unexpected errors.
        """
        if not self.enabled or not text or not isinstance(text, str):
            return text

        try:
            scrubbed, placeholders = self._protect_allowlist(text)

            # 1. Regex pass (secrets, credentials, emails, phones, tax IDs, credit cards)
            for name, pattern, replacement in self._compiled_patterns:
                if name == "intl_phone":

                    def _validate_intl_phone(
                        match: re.Match[str],
                        _repl: str = replacement,
                        _name: str = name,
                    ) -> str:
                        # ITU-T E.164 international numbers contain 8–15 digits
                        digit_count = sum(ch.isdigit() for ch in match.group(0))
                        if 8 <= digit_count <= 15:
                            self._redaction_counts[_name] += 1
                            return _repl
                        return match.group(0)

                    scrubbed = pattern.sub(_validate_intl_phone, scrubbed)
                else:
                    scrubbed, count = pattern.subn(replacement, scrubbed)
                    if count:
                        self._redaction_counts[name] += count

            # 2. Optional spaCy NER pass (if enabled and spaCy is available)
            if self.use_spacy_ner:
                nlp = _get_spacy_nlp()
                if nlp is not None:
                    doc = nlp(scrubbed)
                    # Replace entities from right to left to preserve character offsets
                    ents = sorted(doc.ents, key=lambda e: e.start_char, reverse=True)
                    for ent in ents:
                        repl = _NER_LABEL_MAP.get(ent.label_)
                        span_txt = scrubbed[ent.start_char : ent.end_char]
                        if (
                            repl
                            and not span_txt.startswith("[REDACTED_")
                            and not span_txt.startswith("__AL_ALLOW_")
                        ):
                            scrubbed = scrubbed[: ent.start_char] + repl + scrubbed[ent.end_char :]
                            self._redaction_counts[f"ner_{ent.label_.lower()}"] += 1

            return self._restore_allowlist(scrubbed, placeholders)
        except Exception as exc:
            logger.warning("PIIScrubber.scrub_text failed safely: %s", exc)
            return text

    def scrub_value(self, value: Any) -> Any:
        """Recursively scrub strings inside dicts, lists, and tuples."""
        if not self.enabled:
            return value

        try:
            if isinstance(value, str):
                return self.scrub_text(value)
            if isinstance(value, dict):
                return {k: self.scrub_value(v) for k, v in value.items()}
            if isinstance(value, list):
                return [self.scrub_value(item) for item in value]
            if isinstance(value, tuple):
                return tuple(self.scrub_value(item) for item in value)
            return value
        except Exception as exc:
            logger.warning("PIIScrubber.scrub_value failed safely: %s", exc)
            return value

    def scrub_step(self, step: AgentStep) -> AgentStep:
        """Scrub all text and state fields on an AgentStep in-place."""
        if not self.enabled or step is None:
            return step

        try:
            if step.input:
                step.input = self.scrub_text(step.input)
            if step.output:
                step.output = self.scrub_text(step.output)
            if step.prompt:
                step.prompt = self.scrub_text(step.prompt)
            if step.error:
                step.error = self.scrub_text(step.error)
            if step.handoff is not None:
                step.handoff.input_state = self.scrub_value(step.handoff.input_state)
                step.handoff.filtered_state = self.scrub_value(step.handoff.filtered_state)
                step.handoff.output_state = self.scrub_value(step.handoff.output_state)
        except Exception as exc:
            logger.warning("PIIScrubber.scrub_step failed safely: %s", exc)

        return step

    def scrub_span(self, span: Any) -> Any:
        """Scrub input, output, error, and OpenInference attributes on a TraceSpan in-place."""
        if not self.enabled or span is None:
            return span

        try:
            if getattr(span, "input", None):
                span.input = self.scrub_value(span.input)
            if getattr(span, "output", None):
                span.output = self.scrub_value(span.output)
            if getattr(span, "error", None):
                span.error = self.scrub_text(str(span.error))
            if getattr(span, "attributes", None):
                span.attributes = self.scrub_value(span.attributes)
        except Exception as exc:
            logger.warning("PIIScrubber.scrub_span failed safely: %s", exc)

        return span

    def scrub_trace(self, trace: RunTrace) -> RunTrace:
        """Scrub expected_output, all steps, and all hierarchical spans on a RunTrace in-place."""
        if not self.enabled or trace is None:
            return trace

        try:
            if getattr(trace, "expected_output", None):
                trace.expected_output = self.scrub_text(str(trace.expected_output))
            for step in trace.steps:
                self.scrub_step(step)
            for span in getattr(trace, "spans", None) or []:
                self.scrub_span(span)
        except Exception as exc:
            logger.warning("PIIScrubber.scrub_trace failed safely: %s", exc)

        return trace

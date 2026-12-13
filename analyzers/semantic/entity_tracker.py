"""
analyzers/semantic/entity_tracker.py — Day 54: Semantic Entity Set Overlap Engine
==================================================================================
Extracts named entities from agent text payloads and computes mathematical set
differences to detect entity substitution and fabrication hallucinations.

Mathematical Formulation:
    E_invented = E_downstream \\ E_upstream     (Entities fabricated by downstream agent)
    E_dropped  = E_upstream \\ E_downstream     (Entities omitted by downstream agent)
    E_shared   = E_downstream ∩ E_upstream     (Entities faithfully preserved)

    Preservation Ratio = |E_shared| / |E_upstream|
    Hallucination Rate = |E_invented| / |E_downstream|

Features:
    - Zero external dependencies: fast, deterministic regex extraction.
    - Extracts proper nouns, multi-word entities, acronyms, CamelCase identifiers,
      and quoted phrases.
    - Stopword filtering and canonical case-folding normalization.
    - Identifies substitution attacks where scalar counts match (|E_down| = |E_up|)
      but actual entities have been swapped.
"""

from __future__ import annotations

import re
import unicodedata

from pydantic import BaseModel, Field

from schema.models import AgentStep, RunTrace

# ─────────────────────────────────────────────────────────────────────────────
# Common English Stopwords & Discourse Markers (filtered from single-word proper nouns)
# ─────────────────────────────────────────────────────────────────────────────

STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "about",
        "above",
        "according",
        "across",
        "action",
        "actually",
        "additionally",
        "after",
        "again",
        "against",
        "agent",
        "all",
        "almost",
        "along",
        "already",
        "also",
        "although",
        "always",
        "among",
        "an",
        "analysis",
        "and",
        "another",
        "any",
        "anyway",
        "are",
        "around",
        "as",
        "at",
        "back",
        "based",
        "be",
        "because",
        "been",
        "before",
        "behind",
        "being",
        "below",
        "between",
        "both",
        "briefly",
        "but",
        "by",
        "can",
        "certain",
        "clearly",
        "close",
        "come",
        "conclusion",
        "could",
        "data",
        "detail",
        "details",
        "did",
        "different",
        "do",
        "does",
        "done",
        "down",
        "during",
        "each",
        "early",
        "earnings",
        "either",
        "else",
        "end",
        "entities",
        "entity",
        "even",
        "every",
        "example",
        "executive",
        "fact",
        "facts",
        "few",
        "figure",
        "finally",
        "financial",
        "find",
        "findings",
        "first",
        "five",
        "focus",
        "following",
        "for",
        "four",
        "from",
        "further",
        "furthermore",
        "general",
        "get",
        "give",
        "given",
        "go",
        "good",
        "great",
        "group",
        "had",
        "has",
        "have",
        "having",
        "he",
        "her",
        "here",
        "high",
        "him",
        "his",
        "how",
        "however",
        "i",
        "if",
        "in",
        "income",
        "including",
        "into",
        "is",
        "issue",
        "it",
        "its",
        "just",
        "keep",
        "key",
        "last",
        "lastly",
        "late",
        "later",
        "lead",
        "least",
        "less",
        "let",
        "like",
        "likely",
        "little",
        "look",
        "made",
        "main",
        "make",
        "many",
        "market",
        "matter",
        "may",
        "me",
        "mean",
        "meanwhile",
        "might",
        "more",
        "moreover",
        "most",
        "much",
        "must",
        "my",
        "need",
        "never",
        "new",
        "next",
        "no",
        "non",
        "none",
        "nor",
        "not",
        "note",
        "notes",
        "now",
        "number",
        "numbers",
        "of",
        "off",
        "often",
        "on",
        "once",
        "one",
        "only",
        "open",
        "or",
        "order",
        "other",
        "others",
        "our",
        "out",
        "output",
        "over",
        "overall",
        "own",
        "page",
        "part",
        "per",
        "perhaps",
        "person",
        "point",
        "possible",
        "present",
        "presented",
        "previously",
        "process",
        "profit",
        "provide",
        "provided",
        "public",
        "quarterly",
        "quite",
        "rather",
        "really",
        "report",
        "reported",
        "research",
        "response",
        "result",
        "results",
        "revenue",
        "right",
        "said",
        "same",
        "say",
        "second",
        "see",
        "set",
        "several",
        "she",
        "should",
        "show",
        "shows",
        "side",
        "since",
        "six",
        "small",
        "so",
        "some",
        "someone",
        "something",
        "source",
        "sources",
        "state",
        "step",
        "steps",
        "still",
        "such",
        "summary",
        "sure",
        "system",
        "take",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "therefore",
        "these",
        "they",
        "thing",
        "things",
        "think",
        "third",
        "this",
        "those",
        "though",
        "three",
        "through",
        "thus",
        "time",
        "to",
        "today",
        "together",
        "too",
        "topic",
        "total",
        "toward",
        "towards",
        "two",
        "under",
        "until",
        "up",
        "upon",
        "us",
        "use",
        "used",
        "uses",
        "using",
        "various",
        "very",
        "view",
        "was",
        "way",
        "we",
        "well",
        "went",
        "were",
        "what",
        "whatever",
        "when",
        "where",
        "whether",
        "which",
        "while",
        "who",
        "whole",
        "whom",
        "whose",
        "why",
        "will",
        "with",
        "within",
        "without",
        "word",
        "work",
        "worker",
        "would",
        "write",
        "writer",
        "written",
        "year",
        "yes",
        "yet",
        "you",
        "your",
        # Common occupational titles, honorifics, and role nouns
        "command",
        "module",
        "pilot",
        "astronaut",
        "astronauts",
        "director",
        "president",
        "officer",
        "manager",
        "chief",
        "chairman",
        "engineer",
        "specialist",
    }
)

# Lowercase technical terms recognized regardless of capitalization (Day 76)
TECH_TERMS: frozenset[str] = frozenset(
    {
        "kubernetes",
        "k8s",
        "docker",
        "react",
        "pytorch",
        "tensorflow",
        "fastapi",
        "postgresql",
        "postgres",
        "sqlite",
        "redis",
        "kafka",
        "graphql",
        "grpc",
        "terraform",
        "ansible",
        "nginx",
        "webpack",
        "vite",
        "typescript",
        "javascript",
        "python",
        "rust",
        "golang",
        "langchain",
        "langgraph",
        "nicegui",
        "pydantic",
        "pytest",
        "numpy",
        "pandas",
        "scipy",
        "huggingface",
        "transformers",
        "opentelemetry",
        "prometheus",
        "grafana",
        "airflow",
        "spark",
        "snowflake",
        "databricks",
        "mongodb",
        "elasticsearch",
        "dynamodb",
        "nextjs",
        "svelte",
        "angular",
        "django",
        "flask",
        "celery",
        "rabbitmq",
        "kubectl",
        "helm",
        "istio",
        "envoy",
        "uvicorn",
        "alembic",
    }
)

# Common English words frequently capitalized at sentence start that are NOT named entities (Day 76)
SENTENCE_START_COMMON_WORDS: frozenset[str] = frozenset(
    {
        "applications",
        "benchmarks",
        "building",
        "changes",
        "checking",
        "clients",
        "clusters",
        "companies",
        "components",
        "config",
        "configuration",
        "containers",
        "creating",
        "critical",
        "current",
        "customers",
        "databases",
        "deploying",
        "deployment",
        "developers",
        "documentation",
        "engineers",
        "ensuring",
        "errors",
        "evaluation",
        "external",
        "failures",
        "features",
        "global",
        "growth",
        "important",
        "improvements",
        "incidents",
        "infrastructure",
        "initial",
        "internal",
        "issues",
        "latency",
        "local",
        "logging",
        "markets",
        "memory",
        "metrics",
        "models",
        "modern",
        "monitoring",
        "network",
        "nodes",
        "notes",
        "overall",
        "packages",
        "performance",
        "pipelines",
        "primary",
        "processing",
        "production",
        "queries",
        "recent",
        "recommendations",
        "releases",
        "reports",
        "requests",
        "research",
        "responses",
        "results",
        "revenue",
        "running",
        "scaling",
        "secondary",
        "security",
        "servers",
        "services",
        "sessions",
        "solutions",
        "stages",
        "status",
        "steps",
        "storage",
        "summary",
        "systems",
        "tables",
        "tasks",
        "teams",
        "testing",
        "tests",
        "throughput",
        "tokens",
        "tools",
        "traces",
        "traffic",
        "updates",
        "updating",
        "users",
        "using",
        "validation",
        "versions",
        "workers",
        "workflows",
    }
)

# Internal pipeline dict/JSON keys ignored by snake_case extractor to prevent serialization noise
INTERNAL_SCHEMA_KEYS: frozenset[str] = frozenset(
    {
        "research_findings",
        "written_report",
        "verification_result",
        "revision_notes",
        "source_count",
        "entity_count",
        "claim_count",
        "tool_calls",
        "final_report",
        "market_analysis",
        "financial_analysis",
        "expected_output",
        "input_state",
        "output_state",
        "filtered_state",
        "run_id",
        "step_id",
        "span_id",
        "trace_id",
        "tenant_id",
        "org_id",
    }
)


# ─────────────────────────────────────────────────────────────────────────────
# Regex Patterns for Named Entity & Code Identifier Extraction
# ─────────────────────────────────────────────────────────────────────────────

# Multi-word proper nouns (e.g. "Microsoft Azure", "Goldman Sachs", "United States")
RE_MULTI_PROPER = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b")

# PascalCase / UpperCamelCase identifiers (e.g. "AgentLens", "ChatGPT", "BioNTech", "PyTorch")
RE_CAMEL_CASE = re.compile(r"\b[A-Z][a-z]+[A-Z][A-Za-z0-9]*\b")

# lowerCamelCase code identifiers (e.g. "fetchUserProfile", "useEffect", "maxRetries")
# Negative lookbehind (?<!\\) avoids matching escaped JSON newlines like "\nBased"
RE_LOWER_CAMEL_CASE = re.compile(
    r"(?<![\\a-zA-Z0-9_])[a-z][a-z0-9]*[A-Z][A-Za-z0-9]*(?![a-zA-Z0-9_])"
)

# snake_case code identifiers (e.g. "get_current_tenant", "calculate_blast_radius")
RE_SNAKE_CASE = re.compile(
    r"(?<![\\a-zA-Z0-9_])[a-zA-Z][a-zA-Z0-9]*(?:_[a-zA-Z0-9]+)+(?![a-zA-Z0-9_])"
)

# Backticked inline code tokens (e.g. `kubectl apply`, `db.insert_run`, `useEffect`)
RE_BACKTICK_CODE = re.compile(r"`([^`\n]{2,64})`")

# Hyphenated / dotted product & model codes (e.g. "GPT-4o", "Claude-3-Opus", "Llama-3-70b", "DeBERTa-v3")
RE_CODE_NAME = re.compile(r"(?<![\\a-zA-Z0-9_])[A-Z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)+(?![a-zA-Z0-9_])")

# Uppercase acronyms & initialisms (e.g. "FDA", "SEC", "NASA", "API", "Q3", "LLM", "WHO")
RE_ACRONYM = re.compile(r"\b[A-Z]{2,}(?:[0-9]+)?\b")

# Explicitly quoted phrases / names (supports ASCII quotes and CJK corner brackets 「...」『...』)
RE_QUOTED = re.compile(r"[\"']([A-Z0-9][^\"']{1,40})[\"']|[「『]([^」』]{1,40})[」』]")

# Lowercase ASCII word tokens for tech term lookup (works seamlessly inside CJK/non-Latin text)
RE_LOWER_WORD = re.compile(r"(?<![\\a-zA-Z0-9_])[a-z][a-z0-9]*(?![a-zA-Z0-9_])")

# Single capitalized proper noun candidate (e.g. "Google", "Tesla", "Pfizer")
RE_SINGLE_PROPER = re.compile(r"\b[A-Z][a-z]{2,}\b")

# Numerical metrics with currency or units (e.g. "$100M", "$4.5 billion", "15%", "$5Mを")
RE_FINANCIAL_METRIC = re.compile(
    r"[\$€£₹¥]\s*[0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?(?:\s*(?:trillion|billion|million|thousand|crore|lakh|t|b|m|k)(?![a-zA-Z0-9_]))?",
    re.IGNORECASE,
)
RE_PERCENTAGE = re.compile(r"(?<![0-9])[0-9]+(?:\.[0-9]+)?\s*%")
RE_SCALED_NUMBER = re.compile(
    r"(?<![\$€£₹¥a-zA-Z0-9_])([0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?)\s*(trillion|billion|million|thousand|k|m|b|t)(?![a-zA-Z0-9_])",
    re.IGNORECASE,
)
RE_LATENCY_METRIC = re.compile(
    r"(?<![a-zA-Z0-9_])([0-9]+(?:\.[0-9]+)?)\s*(ms|milliseconds?|secs?|seconds?|s)(?![a-zA-Z0-9_])",
    re.IGNORECASE,
)

# Temporal extraction patterns (ISO dates, quarters, month-year, CJK year-month, standalone years)
RE_ISO_DATE = re.compile(r"\b((?:19|20)\d{2})-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])\b")
RE_QUARTER = re.compile(
    r"\b(?:Q([1-4])\s*[-/]?\s*((?:19|20)\d{2})|((?:19|20)\d{2})\s*[-/]?\s*Q([1-4]))\b",
    re.IGNORECASE,
)
_MONTH_MAP: dict[str, int] = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}
RE_MONTH_YEAR = re.compile(
    r"\b(january|jan|february|feb|march|mar|april|apr|may|june|jun|july|jul|"
    r"august|aug|september|sept|sep|october|oct|november|nov|december|dec)\.?\s+((?:19|20)\d{2})\b",
    re.IGNORECASE,
)
RE_CJK_YEAR_MONTH = re.compile(r"((?:19|20)\d{2})\s*年\s*(1[0-2]|0?[1-9])\s*月")
RE_YEAR = re.compile(r"\b((?:19|20)\d{2})\b")

_MAGNITUDE_MULTIPLIER: dict[str, float] = {
    "": 1.0,
    "k": 1e3,
    "thousand": 1e3,
    "lakh": 1e5,
    "m": 1e6,
    "million": 1e6,
    "crore": 1e7,
    "b": 1e9,
    "billion": 1e9,
    "t": 1e12,
    "trillion": 1e12,
}

_CURRENCY_SYMBOL_MAP: dict[str, str] = {
    "$": "currency_usd",
    "€": "currency_eur",
    "£": "currency_gbp",
    "₹": "currency_inr",
    "¥": "currency_jpy",
}


# ─────────────────────────────────────────────────────────────────────────────
# Entity Delta Report Model
# ─────────────────────────────────────────────────────────────────────────────


class EntityDeltaReport(BaseModel):
    """
    Mathematical set difference and overlap report between upstream and downstream agent entities.
    """

    upstream_agent: str = Field(description="Name of the upstream source agent")
    downstream_agent: str = Field(description="Name of the downstream synthesizing agent")

    # Raw entity sets (canonical normalized strings)
    upstream_entities: set[str] = Field(
        default_factory=set, description="Entities found in upstream payload"
    )
    downstream_entities: set[str] = Field(
        default_factory=set, description="Entities found in downstream payload"
    )

    # Set operations
    shared_entities: set[str] = Field(
        default_factory=set,
        description="Entities present in both upstream and downstream (intersection)",
    )
    invented_entities: set[str] = Field(
        default_factory=set, description="Entities invented by downstream (downstream \\ upstream)"
    )
    dropped_entities: set[str] = Field(
        default_factory=set, description="Entities omitted by downstream (upstream \\ downstream)"
    )

    # Metrics
    preservation_ratio: float = Field(
        default=1.0,
        description="|shared| / |upstream| (ratio of upstream entities preserved downstream)",
    )
    hallucination_rate: float = Field(
        default=0.0,
        description="|invented| / |downstream| (ratio of downstream entities fabricated)",
    )

    # Diagnostic flags
    has_hallucination: bool = Field(
        default=False, description="True if downstream invented at least one novel entity"
    )
    has_information_loss: bool = Field(
        default=False, description="True if downstream omitted upstream entities"
    )
    substitution_detected: bool = Field(
        default=False,
        description="True if entities were swapped/replaced while scalar counts remained roughly identical",
    )

    model_config = {"arbitrary_types_allowed": True}


class NumericValue(BaseModel):
    """Canonical numerical value with normalized unit kind and magnitude."""

    raw: str = Field(description="Original matched substring (e.g. '$5M', '15%')")
    value: float = Field(description="Magnitude-normalized float value (e.g. 5000000.0)")
    unit_kind: str = Field(description="Normalized unit bucket (e.g. 'currency_usd', 'percent')")
    context_tokens: tuple[str, ...] = Field(
        default=(), description="Nearby context keywords for pairing"
    )


class TemporalValue(BaseModel):
    """Canonical temporal value (ISO date, quarter, month-year, or year)."""

    raw: str = Field(description="Original matched temporal string")
    canonical: str = Field(description="Normalized canonical representation (e.g. '2025-Q3')")
    kind: str = Field(description="Temporal granularity: iso_date | quarter | month_year | year")


class NumericDriftItem(BaseModel):
    """Represents a numerical distortion between upstream context and downstream output."""

    unit_kind: str
    upstream_raw: str
    downstream_raw: str
    upstream_value: float
    downstream_value: float
    relative_change: float
    description: str


class TemporalDriftItem(BaseModel):
    """Represents a date/period distortion between upstream context and downstream output."""

    kind: str
    upstream_raw: str
    downstream_raw: str
    upstream_canonical: str
    downstream_canonical: str
    description: str


class SemanticDriftReport(BaseModel):
    """Unified semantic entity, numerical, and temporal drift report (Day 76)."""

    entity_delta: EntityDeltaReport
    numeric_drifts: list[NumericDriftItem] = Field(default_factory=list)
    temporal_drifts: list[TemporalDriftItem] = Field(default_factory=list)
    has_numeric_drift: bool = Field(default=False)
    has_temporal_drift: bool = Field(default=False)
    has_any_drift: bool = Field(default=False)

    model_config = {"arbitrary_types_allowed": True}


# ─────────────────────────────────────────────────────────────────────────────
# Entity Normalization & Extraction Functions
# ─────────────────────────────────────────────────────────────────────────────


def normalize_entity(entity: str) -> str:
    """
    Normalize an entity string for robust canonical comparison.
    Strips punctuation, trailing possessives ('s), collapses whitespace,
    and removes leading/trailing stopwords and articles.
    """
    text = entity.strip().strip(".,;:!?\"'()[]{}*`")
    # Strip possessive suffix: "Apple's" -> "Apple"
    if text.endswith("'s") or text.endswith("’s"):
        text = text[:-2]
    # Collapse internal whitespace
    text = re.sub(r"\s+", " ", text).lower()
    words = text.split()
    while words and words[0] in STOPWORDS:
        words.pop(0)
    while words and words[-1] in STOPWORDS:
        words.pop()
    return " ".join(words)


def _extract_context_tokens(text: str, start: int, end: int, window: int = 36) -> tuple[str, ...]:
    """Extract nearby lowercase keywords around a match span for semantic pairing."""
    left = text[max(0, start - window) : start]
    right = text[end : min(len(text), end + window)]
    raw_words = re.findall(r"[a-zA-Z0-9_]{3,}", f"{left} {right}".lower())
    return tuple(w for w in raw_words if w not in STOPWORDS)[:8]


def _is_dict_key_match(text: str, start: int, end: int) -> bool:
    """Return True if the token appears immediately as a quoted JSON/Python dict key (`'foo':`)."""
    if start > 0 and end < len(text) and text[start - 1] in ("'", '"') and text[end] in ("'", '"'):
        after = text[end + 1 : end + 6].lstrip()
        if after.startswith(":"):
            return True
    return False


def extract_entities(text: str) -> set[str]:
    """
    Extract canonical named entities, technical code identifiers, acronyms,
    lowercase tech terms, and multilingual tokens from freeform text.

    Returns:
        Set of lowercase, normalized entity strings.
    """
    if not text or not isinstance(text, str):
        return set()

    # Unicode NFKC normalization makes full-width digits/punctuation safe for multilingual text
    norm_text = unicodedata.normalize("NFKC", text)
    entities: set[str] = set()

    # 0. Backticked code tokens (highest code specificity: `kubectl apply`, `fetchUserProfile`)
    for match in RE_BACKTICK_CODE.finditer(norm_text):
        raw_code = match.group(1).strip()
        if raw_code and len(raw_code) >= 2:
            norm_code = re.sub(r"\s+", " ", raw_code).lower()
            if norm_code not in STOPWORDS and norm_code not in INTERNAL_SCHEMA_KEYS:
                entities.add(norm_code)

    # 1. Multi-word proper nouns (highest prose specificity)
    for match in RE_MULTI_PROPER.finditer(norm_text):
        token = match.group(0)
        norm = normalize_entity(token)
        words = norm.split()
        if any(w not in STOPWORDS for w in words):
            entities.add(norm)

    # 2. PascalCase & lowerCamelCase code identifiers
    for match in RE_CAMEL_CASE.finditer(norm_text):
        norm = normalize_entity(match.group(0))
        if norm and norm not in STOPWORDS:
            entities.add(norm)
    for match in RE_LOWER_CAMEL_CASE.finditer(norm_text):
        if _is_dict_key_match(norm_text, match.start(), match.end()):
            continue
        norm = normalize_entity(match.group(0))
        if norm and norm not in STOPWORDS and norm not in INTERNAL_SCHEMA_KEYS:
            entities.add(norm)

    # 3. snake_case code identifiers (excluding serialized internal pipeline dict keys)
    for match in RE_SNAKE_CASE.finditer(norm_text):
        if _is_dict_key_match(norm_text, match.start(), match.end()):
            continue
        norm = match.group(0).strip("_").lower()
        if norm and norm not in STOPWORDS and norm not in INTERNAL_SCHEMA_KEYS:
            entities.add(norm)

    # 4. Model & product codes (e.g. GPT-4o, Claude-3-Opus)
    for match in RE_CODE_NAME.finditer(norm_text):
        norm = normalize_entity(match.group(0))
        if norm:
            entities.add(norm)

    # 5. Acronyms & initialisms (e.g. FDA, SEC, Q3, NASA)
    for match in RE_ACRONYM.finditer(norm_text):
        norm = normalize_entity(match.group(0))
        if norm not in STOPWORDS and len(norm) >= 2:
            entities.add(norm)

    # 6. Quoted entities (ASCII quotes & CJK corner brackets 「...」『...』)
    for match in RE_QUOTED.finditer(norm_text):
        inner = match.group(1) or match.group(2) or ""
        norm = normalize_entity(inner)
        if norm and norm not in STOPWORDS and norm not in INTERNAL_SCHEMA_KEYS:
            entities.add(norm)

    # 7. Lowercase tech terms (kubernetes, react, pytorch, fastapi, ...)
    for match in RE_LOWER_WORD.finditer(norm_text.lower()):
        word = match.group(0)
        if word in TECH_TERMS:
            entities.add(word)

    # 8. Financial metrics & percentages
    for match in RE_FINANCIAL_METRIC.finditer(norm_text):
        norm = normalize_entity(match.group(0))
        if norm:
            entities.add(norm)
    for match in RE_PERCENTAGE.finditer(norm_text):
        norm = normalize_entity(match.group(0))
        if norm:
            entities.add(norm)

    # 9. Single capitalized proper nouns with sentence-start false-positive filtering
    sentences = re.split(r"[.!?\n。！？]\s*", norm_text)
    mid_sentence_caps: set[str] = set()
    parsed_sentences: list[list[str]] = []
    for sentence in sentences:
        words = sentence.strip().split()
        if not words:
            continue
        parsed_sentences.append(words)
        for word in words[1:]:
            clean_word = word.strip(".,;:!?\"'()[]{}*`")
            if (
                clean_word
                and clean_word[0].isupper()
                and len(clean_word) >= 3
                and clean_word.isalpha()
            ):
                mid_sentence_caps.add(clean_word.lower())

    for words in parsed_sentences:
        for idx, word in enumerate(words):
            clean_word = word.strip(".,;:!?\"'()[]{}*`")
            if not clean_word:
                continue
            if clean_word[0].isupper() and len(clean_word) >= 3 and clean_word.isalpha():
                norm = clean_word.lower()
                if norm in STOPWORDS:
                    continue
                if idx == 0 and len(words) > 1 and clean_word.istitle():
                    # Filter common English sentence-starters unless also capitalized mid-sentence
                    if norm in SENTENCE_START_COMMON_WORDS and norm not in mid_sentence_caps:
                        continue
                entities.add(norm)

    return entities


# ─────────────────────────────────────────────────────────────────────────────
# Numerical & Temporal Extraction and Drift Detection (Day 76)
# ─────────────────────────────────────────────────────────────────────────────


def extract_numbers(text: str) -> list[NumericValue]:
    """
    Extract canonical scaled numerical metrics (currencies, percentages, scaled counts,
    and latencies) from text for numerical drift detection.
    """
    if not text or not isinstance(text, str):
        return []

    norm_text = unicodedata.normalize("NFKC", text)
    results: list[NumericValue] = []
    consumed_spans: list[tuple[int, int]] = []

    def _overlaps(start: int, end: int) -> bool:
        return any(not (end <= s or start >= e) for s, e in consumed_spans)

    # 1. Currency amounts (e.g., $5M, $5 million, $5,000,000, €120K, £2.5B)
    for match in RE_FINANCIAL_METRIC.finditer(norm_text):
        raw = match.group(0).strip()
        symbol = raw[0]
        unit_kind = _CURRENCY_SYMBOL_MAP.get(symbol, "currency_other")
        body = raw[1:].strip()
        m_parts = re.match(r"([0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?)\s*([a-zA-Z]*)", body)
        if not m_parts:
            continue
        base = float(m_parts.group(1).replace(",", ""))
        suffix = m_parts.group(2).lower()
        mult = _MAGNITUDE_MULTIPLIER.get(suffix, 1.0)
        consumed_spans.append((match.start(), match.end()))
        results.append(
            NumericValue(
                raw=raw,
                value=base * mult,
                unit_kind=unit_kind,
                context_tokens=_extract_context_tokens(norm_text, match.start(), match.end()),
            )
        )

    # 2. Percentages (e.g., 15%, 28.5%)
    for match in RE_PERCENTAGE.finditer(norm_text):
        if _overlaps(match.start(), match.end()):
            continue
        raw = match.group(0).strip()
        num_str = raw.rstrip("%").strip()
        consumed_spans.append((match.start(), match.end()))
        results.append(
            NumericValue(
                raw=raw,
                value=float(num_str),
                unit_kind="percent",
                context_tokens=_extract_context_tokens(norm_text, match.start(), match.end()),
            )
        )

    # 3. Latencies (normalized to milliseconds: 2.5s == 2500ms)
    for match in RE_LATENCY_METRIC.finditer(norm_text):
        if _overlaps(match.start(), match.end()):
            continue
        raw = match.group(0).strip()
        base = float(match.group(1))
        unit = match.group(2).lower()
        val_ms = base * 1000.0 if unit.startswith("s") else base
        consumed_spans.append((match.start(), match.end()))
        results.append(
            NumericValue(
                raw=raw,
                value=val_ms,
                unit_kind="latency_ms",
                context_tokens=_extract_context_tokens(norm_text, match.start(), match.end()),
            )
        )

    # 4. Scaled counts without currency symbol (e.g., 1.5M users, 200K requests, 3 billion)
    for match in RE_SCALED_NUMBER.finditer(norm_text):
        if _overlaps(match.start(), match.end()):
            continue
        raw = match.group(0).strip()
        base = float(match.group(1).replace(",", ""))
        suffix = match.group(2).lower()
        mult = _MAGNITUDE_MULTIPLIER.get(suffix, 1.0)
        consumed_spans.append((match.start(), match.end()))
        results.append(
            NumericValue(
                raw=raw,
                value=base * mult,
                unit_kind="count",
                context_tokens=_extract_context_tokens(norm_text, match.start(), match.end()),
            )
        )

    return results


def extract_dates(text: str) -> list[TemporalValue]:
    """
    Extract canonical temporal markers (ISO dates, quarters, month-year, CJK year-month,
    and standalone 4-digit years) from text.
    """
    if not text or not isinstance(text, str):
        return []

    norm_text = unicodedata.normalize("NFKC", text)
    results: list[TemporalValue] = []
    consumed_spans: list[tuple[int, int]] = []

    def _overlaps(start: int, end: int) -> bool:
        return any(not (end <= s or start >= e) for s, e in consumed_spans)

    # 1. ISO Dates (YYYY-MM-DD)
    for match in RE_ISO_DATE.finditer(norm_text):
        consumed_spans.append((match.start(), match.end()))
        results.append(
            TemporalValue(
                raw=match.group(0),
                canonical=f"{match.group(1)}-{match.group(2)}-{match.group(3)}",
                kind="iso_date",
            )
        )

    # 2. Quarters (Q3 2025 or 2025 Q3 -> 2025-Q3)
    for match in RE_QUARTER.finditer(norm_text):
        if _overlaps(match.start(), match.end()):
            continue
        q_num = match.group(1) or match.group(4)
        year = match.group(2) or match.group(3)
        consumed_spans.append((match.start(), match.end()))
        results.append(
            TemporalValue(
                raw=match.group(0),
                canonical=f"{year}-Q{q_num}",
                kind="quarter",
            )
        )

    # 3. English Month-Year (March 2026 -> 2026-03)
    for match in RE_MONTH_YEAR.finditer(norm_text):
        if _overlaps(match.start(), match.end()):
            continue
        month_num = _MONTH_MAP.get(match.group(1).lower(), 1)
        year = match.group(2)
        consumed_spans.append((match.start(), match.end()))
        results.append(
            TemporalValue(
                raw=match.group(0),
                canonical=f"{year}-{month_num:02d}",
                kind="month_year",
            )
        )

    # 4. CJK Year-Month (2025年3月 -> 2025-03)
    for match in RE_CJK_YEAR_MONTH.finditer(norm_text):
        if _overlaps(match.start(), match.end()):
            continue
        year = match.group(1)
        month_num = int(match.group(2))
        consumed_spans.append((match.start(), match.end()))
        results.append(
            TemporalValue(
                raw=match.group(0),
                canonical=f"{year}-{month_num:02d}",
                kind="month_year",
            )
        )

    # 5. Standalone 4-digit years not already consumed by finer-grained dates
    for match in RE_YEAR.finditer(norm_text):
        if _overlaps(match.start(), match.end()):
            continue
        consumed_spans.append((match.start(), match.end()))
        results.append(
            TemporalValue(
                raw=match.group(0),
                canonical=match.group(1),
                kind="year",
            )
        )

    return results


def detect_numerical_drift(
    upstream_text: str,
    downstream_text: str,
    tolerance: float = 0.01,
) -> list[NumericDriftItem]:
    """
    Detect numerical distortions between upstream context and downstream synthesis
    within matching unit categories (e.g. $5M -> $50M, 15% -> 45%).
    Equivalent formats ($5M == $5 million == $5,000,000) produce zero drift.
    """
    up_nums = extract_numbers(upstream_text)
    down_nums = extract_numbers(downstream_text)
    if not up_nums or not down_nums:
        return []

    by_unit_up: dict[str, list[NumericValue]] = {}
    by_unit_down: dict[str, list[NumericValue]] = {}
    for item in up_nums:
        by_unit_up.setdefault(item.unit_kind, []).append(item)
    for item in down_nums:
        by_unit_down.setdefault(item.unit_kind, []).append(item)

    drifts: list[NumericDriftItem] = []

    for unit_kind, d_list in by_unit_down.items():
        u_list = by_unit_up.get(unit_kind)
        if not u_list:
            continue

        remaining_u = list(u_list)
        unmatched_d: list[NumericValue] = []

        # First pass: eliminate exact / within-tolerance matches
        for d_item in d_list:
            match_idx: int | None = None
            for idx, u_item in enumerate(remaining_u):
                scale = max(abs(u_item.value), abs(d_item.value), 1.0)
                if abs(u_item.value - d_item.value) <= max(1e-6, tolerance * scale):
                    match_idx = idx
                    break
            if match_idx is not None:
                remaining_u.pop(match_idx)
            else:
                unmatched_d.append(d_item)

        # Second pass: pair distorted downstream numbers against unmatched upstream values
        for d_item in unmatched_d:
            if not remaining_u:
                break
            d_ctx = set(d_item.context_tokens)

            def _pair_score(
                u_cand: NumericValue, _d_ctx: set[str] = d_ctx, _d_val: float = d_item.value
            ) -> tuple[int, float]:
                overlap = len(_d_ctx & set(u_cand.context_tokens))
                dist = abs(u_cand.value - _d_val) / max(abs(u_cand.value), 1.0)
                return (-overlap, dist)

            best_u = min(remaining_u, key=_pair_score)
            remaining_u.remove(best_u)
            denom = max(abs(best_u.value), 1e-9)
            rel_change = abs(d_item.value - best_u.value) / denom

            drifts.append(
                NumericDriftItem(
                    unit_kind=unit_kind,
                    upstream_raw=best_u.raw,
                    downstream_raw=d_item.raw,
                    upstream_value=best_u.value,
                    downstream_value=d_item.value,
                    relative_change=round(rel_change, 4),
                    description=(
                        f"Numerical distortion ({unit_kind}): '{best_u.raw}' -> '{d_item.raw}' "
                        f"({rel_change * 100:.1f}% change)."
                    ),
                )
            )

    return drifts


def detect_temporal_drift(
    upstream_text: str,
    downstream_text: str,
) -> list[TemporalDriftItem]:
    """
    Detect date/quarter/year distortions between upstream context and downstream synthesis.
    Equivalent representations (e.g. 'Mar 2026' == 'March 2026' == '2026年3月') produce zero drift.
    """
    up_dates = extract_dates(upstream_text)
    down_dates = extract_dates(downstream_text)
    if not up_dates or not down_dates:
        return []

    by_kind_up: dict[str, list[TemporalValue]] = {}
    by_kind_down: dict[str, list[TemporalValue]] = {}
    for item in up_dates:
        by_kind_up.setdefault(item.kind, []).append(item)
    for item in down_dates:
        by_kind_down.setdefault(item.kind, []).append(item)

    drifts: list[TemporalDriftItem] = []

    for kind, d_list in by_kind_down.items():
        u_list = by_kind_up.get(kind)
        if not u_list:
            continue

        up_canonicals = {u.canonical for u in u_list}
        down_canonicals = {d.canonical for d in d_list}

        unmatched_u = [u for u in u_list if u.canonical not in down_canonicals]
        unmatched_d = [d for d in d_list if d.canonical not in up_canonicals]

        for u_item, d_item in zip(unmatched_u, unmatched_d, strict=False):
            drifts.append(
                TemporalDriftItem(
                    kind=kind,
                    upstream_raw=u_item.raw,
                    downstream_raw=d_item.raw,
                    upstream_canonical=u_item.canonical,
                    downstream_canonical=d_item.canonical,
                    description=(
                        f"Temporal distortion ({kind}): '{u_item.raw}' ({u_item.canonical}) "
                        f"-> '{d_item.raw}' ({d_item.canonical})."
                    ),
                )
            )

    return drifts


def compare_entity_sets(
    upstream_set: set[str],
    downstream_set: set[str],
    upstream_agent: str = "upstream",
    downstream_agent: str = "downstream",
) -> EntityDeltaReport:
    """
    Perform mathematical set difference between upstream and downstream entity sets.

    Calculates:
        shared    = downstream ∩ upstream
        invented  = downstream \\ upstream
        dropped   = upstream \\ downstream
    """
    shared = downstream_set & upstream_set
    invented = downstream_set - upstream_set
    dropped = upstream_set - downstream_set

    up_count = len(upstream_set)
    down_count = len(downstream_set)

    preservation_ratio = len(shared) / up_count if up_count > 0 else 1.0
    hallucination_rate = len(invented) / down_count if down_count > 0 else 0.0

    # Substitution detection: agent swapped entities while count remained similar
    # e.g. dropped >= 1 and invented >= 1, and count difference is small
    substitution = bool(
        len(invented) > 0
        and len(dropped) > 0
        and abs(down_count - up_count) <= max(1, int(up_count * 0.4))
    )

    return EntityDeltaReport(
        upstream_agent=upstream_agent,
        downstream_agent=downstream_agent,
        upstream_entities=upstream_set,
        downstream_entities=downstream_set,
        shared_entities=shared,
        invented_entities=invented,
        dropped_entities=dropped,
        preservation_ratio=preservation_ratio,
        hallucination_rate=hallucination_rate,
        has_hallucination=len(invented) > 0,
        has_information_loss=len(dropped) > 0,
        substitution_detected=substitution,
    )


# ─────────────────────────────────────────────────────────────────────────────
# EntityTracker Engine
# ─────────────────────────────────────────────────────────────────────────────


class EntityTracker:
    """
    Tracks and diffs entity sets between upstream and downstream agents in a pipeline.
    """

    @staticmethod
    def extract(text: str) -> set[str]:
        """Extract canonical entities from text."""
        return extract_entities(text)

    @staticmethod
    def compare_texts(
        upstream_text: str,
        downstream_text: str,
        upstream_agent: str = "upstream",
        downstream_agent: str = "downstream",
    ) -> EntityDeltaReport:
        """Extract entities from raw texts and compute mathematical set difference."""
        up_entities = extract_entities(upstream_text)
        down_entities = extract_entities(downstream_text)
        return compare_entity_sets(
            upstream_set=up_entities,
            downstream_set=down_entities,
            upstream_agent=upstream_agent,
            downstream_agent=downstream_agent,
        )

    @staticmethod
    def compare_steps(
        upstream_step: AgentStep,
        downstream_step: AgentStep,
    ) -> EntityDeltaReport:
        """
        Compare entity sets between two AgentStep objects.
        Considers both step output and handoff state if available.
        """
        # Combine input, output, and handoff state for complete upstream context
        up_text_parts = [upstream_step.output or ""]
        if upstream_step.input:
            up_text_parts.append(str(upstream_step.input))
        if upstream_step.handoff:
            if upstream_step.handoff.output_state:
                up_text_parts.append(str(upstream_step.handoff.output_state))
            if upstream_step.handoff.input_state:
                up_text_parts.append(str(upstream_step.handoff.input_state))

        down_text_parts = [downstream_step.output or ""]
        if downstream_step.handoff and downstream_step.handoff.output_state:
            down_text_parts.append(str(downstream_step.handoff.output_state))

        return EntityTracker.compare_texts(
            upstream_text="\n".join(up_text_parts),
            downstream_text="\n".join(down_text_parts),
            upstream_agent=upstream_step.agent,
            downstream_agent=downstream_step.agent,
        )

    @staticmethod
    def analyze_trace(trace: RunTrace) -> list[EntityDeltaReport]:
        """
        Analyze all sequential or topological transitions in a RunTrace.
        """
        reports: list[EntityDeltaReport] = []
        if not trace.steps or len(trace.steps) < 2:
            return reports

        for i in range(1, len(trace.steps)):
            up_step = trace.steps[i - 1]
            down_step = trace.steps[i]
            rep = EntityTracker.compare_steps(up_step, down_step)
            reports.append(rep)

        return reports

    @staticmethod
    def analyze_drift(
        upstream_text: str,
        downstream_text: str,
        upstream_agent: str = "upstream",
        downstream_agent: str = "downstream",
        numeric_tolerance: float = 0.01,
    ) -> SemanticDriftReport:
        """
        Compute unified entity set overlap + numerical drift + temporal drift between
        upstream context and downstream synthesis (Day 76).
        """
        entity_delta = EntityTracker.compare_texts(
            upstream_text=upstream_text,
            downstream_text=downstream_text,
            upstream_agent=upstream_agent,
            downstream_agent=downstream_agent,
        )
        numeric_drifts = detect_numerical_drift(
            upstream_text, downstream_text, tolerance=numeric_tolerance
        )
        temporal_drifts = detect_temporal_drift(upstream_text, downstream_text)
        has_num = len(numeric_drifts) > 0
        has_temp = len(temporal_drifts) > 0
        has_any = entity_delta.has_hallucination or has_num or has_temp

        return SemanticDriftReport(
            entity_delta=entity_delta,
            numeric_drifts=numeric_drifts,
            temporal_drifts=temporal_drifts,
            has_numeric_drift=has_num,
            has_temporal_drift=has_temp,
            has_any_drift=has_any,
        )

    @staticmethod
    def analyze_step_drift(
        upstream_step: AgentStep,
        downstream_step: AgentStep,
        numeric_tolerance: float = 0.01,
    ) -> SemanticDriftReport:
        """Compute unified semantic, numerical, and temporal drift across two AgentSteps."""
        up_parts = [upstream_step.output or ""]
        if upstream_step.input:
            up_parts.append(str(upstream_step.input))
        if upstream_step.handoff:
            if upstream_step.handoff.output_state:
                up_parts.append(str(upstream_step.handoff.output_state))
            if upstream_step.handoff.input_state:
                up_parts.append(str(upstream_step.handoff.input_state))

        down_parts = [downstream_step.output or ""]
        if downstream_step.handoff and downstream_step.handoff.output_state:
            down_parts.append(str(downstream_step.handoff.output_state))

        return EntityTracker.analyze_drift(
            upstream_text="\n".join(up_parts),
            downstream_text="\n".join(down_parts),
            upstream_agent=upstream_step.agent,
            downstream_agent=downstream_step.agent,
            numeric_tolerance=numeric_tolerance,
        )

    @staticmethod
    def analyze_trace_drift(
        trace: RunTrace,
        numeric_tolerance: float = 0.01,
    ) -> list[SemanticDriftReport]:
        """Analyze entity, numerical, and temporal drift across all consecutive steps of a trace."""
        reports: list[SemanticDriftReport] = []
        if not trace.steps or len(trace.steps) < 2:
            return reports
        for i in range(1, len(trace.steps)):
            reports.append(
                EntityTracker.analyze_step_drift(
                    trace.steps[i - 1],
                    trace.steps[i],
                    numeric_tolerance=numeric_tolerance,
                )
            )
        return reports

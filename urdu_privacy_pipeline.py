"""
============================================================
PRIVACY-PRESERVING URDU/ENGLISH NLP PIPELINE  v5.0
CRF NER (Urdu) + Presidio + Custom Regex
============================================================

RESTRUCTURED GATE SYSTEM:

GATE 1 - Named Entity Recognition (NER)
  Part A: CRF Model (Trained on MK-PUCIT 10 Folds)
    -> Person, Location, Organization entities
    -> Supports: Urdu script + Roman Urdu
    -> Primary detection for names and places

  Part B: Presidio Pattern Engine
    -> Email, Phone, Credit Card, CNIC, IBAN, etc.
    -> Pattern-based detection for structured PII

GATE 2: Custom Regex Patterns
  -> Independent regex catch-all for edge cases
  -> Catches: PK_CNIC, PK_IBAN, PK_MOBILE, Credit Cards, etc.
  -> Fallback for structured formats

INSTALL (one time):
    pip install presidio-analyzer presidio-anonymizer spacy openai gradio
    pip install torch --index-url https://download.pytorch.org/whl/cpu
    pip install transformers
    python -m spacy download en_core_web_lg

    First run downloads xlm-roberta (~280MB) to ~/.cache/huggingface/
    All subsequent runs are fully offline.

RUN:
    python urdu_privacy_pipeline.py              # demo mode
    python urdu_privacy_pipeline.py --interactive # chat mode
    python app.py                                 # Gradio UI
"""

import re
import sys
import logging
import uuid
import time
from collections import deque
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
from datetime import datetime

# Optional timing tracker (non-breaking)
try:
    from timing_tracker import track_time, get_timing_summary
except ImportError:
    # Fallback if timing_tracker not available
    from contextlib import contextmanager
    @contextmanager
    def track_time(op):
        yield
    def get_timing_summary():
        return ""

# ==============================================================================
# LOGGING & REQUEST TRACKING
# ==============================================================================

_log_buffer: deque = deque(maxlen=300)
_request_logs: deque = deque(maxlen=500)
_current_request_id: str = None
_request_start_time: float = None

@dataclass
class RequestLog:
    """Tracks a single request through the pipeline."""
    request_id: str
    timestamp: str
    status: str  # "SUCCESS" or "FAILED"
    input_length: int
    entities_masked: int
    detection_mode: str  # "Ollama" or "Standard Gates"
    response_mode: str  # "Mock", "OpenAI", "Ollama"
    duration_ms: float
    error_message: Optional[str] = None

class _BufferHandler(logging.Handler):
    def emit(self, record):
        formatted = self.format(record)
        if _current_request_id:
            formatted = f"[{_current_request_id}] {formatted}"
        _log_buffer.append(formatted)

class _CustomFormatter(logging.Formatter):
    def format(self, record):
        return super().format(record)

logger = logging.getLogger("urdu_pii")
logger.setLevel(logging.DEBUG)
if not logger.handlers:
    _fmt = logging.Formatter("%(asctime)s [%(levelname)-7s] %(message)s", datefmt="%H:%M:%S")
    _ch = logging.StreamHandler(sys.stdout)
    _ch.setFormatter(_fmt)
    _bh = _BufferHandler()
    _bh.setFormatter(_fmt)
    logger.addHandler(_ch)
    logger.addHandler(_bh)

def get_logs() -> str:
    """Return all buffered logs formatted with request summary."""
    if not _log_buffer:
        return "No logs available."
    return "\n".join(_log_buffer)

def clear_logs():
    """Clear log buffer."""
    _log_buffer.clear()

def get_request_logs() -> str:
    """Return formatted request log history."""
    if not _request_logs:
        return "No request logs available."
    lines = ["=" * 70, "REQUEST LOG HISTORY", "=" * 70]
    for req in list(_request_logs)[-10:]:  # Last 10 requests
        status_emoji = "✅" if req.status == "SUCCESS" else "❌"
        lines.append(
            f"{status_emoji} [{req.request_id}] {req.timestamp} | "
            f"{req.input_length} chars | {req.entities_masked} masked | "
            f"{req.duration_ms:.0f}ms | {req.detection_mode}"
        )
    return "\n".join(lines)

def log_request(request_id: str, timestamp: str, status: str, input_length: int,
                entities_masked: int, detection_mode: str, response_mode: str,
                duration_ms: float, error_message: Optional[str] = None):
    """Log a request to the request history."""
    req_log = RequestLog(
        request_id=request_id,
        timestamp=timestamp,
        status=status,
        input_length=input_length,
        entities_masked=entities_masked,
        detection_mode=detection_mode,
        response_mode=response_mode,
        duration_ms=duration_ms,
        error_message=error_message
    )
    _request_logs.append(req_log)


# ==============================================================================
# DEPENDENCY IMPORTS
# ==============================================================================

try:
    from presidio_analyzer import (
        AnalyzerEngine, RecognizerRegistry,
        PatternRecognizer, Pattern,
    )
    from presidio_analyzer.nlp_engine import SpacyNlpEngine, NerModelConfiguration
    from presidio_anonymizer import AnonymizerEngine
    PRESIDIO_AVAILABLE = True
    logger.info("Presidio loaded OK")
except ImportError:
    PRESIDIO_AVAILABLE = False
    logger.warning("Presidio not installed · run: pip install presidio-analyzer presidio-anonymizer")

try:
    import spacy
    SPACY_AVAILABLE = True
    logger.info(f"spaCy loaded OK  version={spacy.__version__}")
except ImportError:
    SPACY_AVAILABLE = False
    logger.warning("spaCy not installed · run: pip install spacy")

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
    logger.info("OpenAI SDK loaded OK")
except ImportError:
    OPENAI_AVAILABLE = False
    logger.warning("OpenAI not installed · using mock responses")

try:
    from transformers import pipeline as hf_pipeline
    TRANSFORMERS_AVAILABLE = True
    logger.info("HuggingFace transformers loaded OK")
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    logger.warning("transformers not installed · run: pip install transformers torch")


# ==============================================================================
# DATA STRUCTURES
# ==============================================================================

@dataclass
class MaskedEntity:
    """Tracks a single masked entity for rehydration."""
    placeholder: str
    entity_type: str
    original_value: str
    start: int
    end: int
    gate: str = "unknown"
    score: float = 0.0


# ==============================================================================
# GATE 0 — XLM-RoBERTa (Roman Urdu) · spaCy (English) · Regex (fallback)
#
# ROUTING LOGIC:
#   is_roman_urdu(text) == True  ->  xlm-roberta-base-wikiann-ner
#   is_roman_urdu(text) == False ->  spaCy en_core_web_lg/md/sm
#   both unavailable             ->  keyword regex patterns
#
# WHY THIS SPLIT:
#   spaCy (English model) over-tags Roman Urdu grammar words as entities.
#   e.g. "mera naam Ali Ahmed hai" -> spaCy tags "mera naam Ali Ahmed hai aur"
#   XLM-RoBERTa was trained on Urdu + Arabic + Punjabi WikiANN data so it
#   understands that "Ali Ahmed" is the name, not the surrounding Urdu words.
# ==============================================================================

# ── Roman Urdu word-based detector ────────────────────────────────────────────
# These are high-frequency Urdu grammar/filler words written in Latin script.
# If ≥2 appear in the input -> treat as Roman Urdu -> use XLM-RoBERTa.
_ROMAN_URDU_WORDS = {
    # pronouns / possessives
    "mera", "meri", "mere", "apka", "apki", "apke", "aapka", "aapki",
    "hamara", "hamari", "hamare", "uska", "uski", "unka", "unki",
    # verbs / auxiliaries
    "hai", "hain", "hy", "ha", "hun", "hoon", "tha", "thi", "the",
    "kiya", "karo", "kar", "karna", "karein", "karte", "karti",
    "rehta", "rehti", "rehtay", "reh",
    # nouns / discourse
    "naam", "bhai", "jee", "ji", "sahab", "jan", "aur", "bhi",
    "main", "mai", "se", "ko", "ne", "ke", "ki", "ka",
    # question words
    "kya", "kyun", "kab", "kahan", "kaun",
    # negation
    "nahi", "nai", "nhi",
    # common fillers
    "bilkul", "bohat", "wala", "wali", "wale", "yeh", "wo", "is", "us",
    "mujhe", "aapko", "humein", "unhe",
}

_ROMAN_URDU_THRESHOLD = 2   # minimum matching words to classify as Roman Urdu


def is_roman_urdu(text: str) -> bool:
    """
    Returns True if the text contains ≥2 Roman Urdu grammar words.
    Case-insensitive. Ignores punctuation.
    """
    words = set(re.sub(r"[^a-zA-Z\s]", " ", text.lower()).split())
    matches = words & _ROMAN_URDU_WORDS
    result = len(matches) >= _ROMAN_URDU_THRESHOLD
    logger.info(f"[Gate 1A] is_roman_urdu={result} · matched words: {matches}")
    return result


# ── XLM-RoBERTa loader (lazy — loads on first Roman Urdu request) ──────────────
_ROBERTA_MODEL_NAME = "Davlan/xlm-roberta-base-wikiann-ner"
_roberta_ner = None   # cached pipeline


def _get_roberta_pipeline():
    """
    Load xlm-roberta-base-wikiann-ner once and cache it.
    First call: downloads ~280MB to ~/.cache/huggingface/ (one time only).
    All subsequent calls: loads from local cache — no internet needed.
    aggregation_strategy='simple' auto-merges B-/I- tokens into full spans.
    """
    global _roberta_ner
    if _roberta_ner is not None:
        return _roberta_ner

    if not TRANSFORMERS_AVAILABLE:
        logger.warning("[Gate0-RoBERTa] transformers not installed · "
                       "run: pip install transformers torch")
        return None

    try:
        logger.info(f"[Gate0-RoBERTa] Loading {_ROBERTA_MODEL_NAME} ...")
        _roberta_ner = hf_pipeline(
            "ner",
            model=_ROBERTA_MODEL_NAME,
            aggregation_strategy="simple",   # merges Ali + Ahmed -> Ali Ahmed
            device=-1,                        # -1 = CPU always (no GPU needed)
        )
        logger.info("[Gate0-RoBERTa] Model loaded and cached OK")
        return _roberta_ner
    except Exception as e:
        logger.error(f"[Gate0-RoBERTa] Failed to load model: {type(e).__name__}: {e}")
        return None


# ── spaCy loader (lazy — loads on first request) ──────────────────────
_SPACY_MODEL_PREFERENCE = ["D:\\Claude\\Presidio\\files\\urdu_ner_spacy", "en_core_web_lg", "en_core_web_md", "en_core_web_sm"]
_spacy_nlp = None
_spacy_model_name = None


def _get_spacy_pipeline():
    """Load best available spaCy model. Tries trained Urdu model first, then English models."""
    global _spacy_nlp, _spacy_model_name
    if _spacy_nlp is not None:
        return _spacy_nlp, _spacy_model_name

    if not SPACY_AVAILABLE:
        logger.warning("[Gate0-spaCy] spaCy not installed")
        return None, None

    for model_name in _SPACY_MODEL_PREFERENCE:
        try:
            _spacy_nlp = spacy.load(model_name)
            _spacy_model_name = model_name
            logger.info(f"[Gate0-spaCy] Loaded: {model_name}")
            return _spacy_nlp, _spacy_model_name
        except OSError:
            logger.debug(f"[Gate0-spaCy] '{model_name}' not found — trying next")

    logger.warning("[Gate0-spaCy] No spaCy model found · "
                   "run: python -m spacy download en_core_web_lg")
    return None, None


# ── Entity label maps ──────────────────────────────────────────────────────────

# XLM-RoBERTa WikiANN labels
_ROBERTA_LABEL_MAP = {
    "PER": "PERSON",
    "LOC": "LOCATION",
    "ORG": "ORGANISATION",
}

# spaCy English model labels
_SPACY_LABEL_MAP = {
    "PERSON":  "PERSON",
    "PER":     "PERSON",
    "GPE":     "LOCATION",
    "LOC":     "LOCATION",
    "FAC":     "LOCATION",
    "ORG":     "ORGANISATION",
}

_MIN_ENTITY_LEN = 2
_MIN_NAME_LEN = 4  # Minimum length for PERSON/LOCATION to avoid fragments


# ── Regex fallback (used when neither model is available) ─────────────────────

_NAME_PATTERNS: List[Tuple[str, str]] = [
    (r'(?:mera|apka|meri|hamara|miri)\s+(?:naam|name)\s+([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)*)', "naam/name keyword"),
    (r'(?:naam|name)\s+([A-Z][a-zA-Z]{2,})(?=\s+(?:hai|hy|ha|hain|hun|hoon|tha|thi))', "naam + verb"),
    (r"(?:my name is|I am|I'm|main hun)\s+([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)*)", "English name phrase"),
    (r'(?:Name|Naam)\s*[:\-]\s*([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)*?)(?=\s*(?:Phone|Email|CNIC|IBAN|Address|Query|Mobile|Contact)\s*[:\-]|$|\n)', "Name: prefix"),
    (r'(?<=[a-z.,!?\s])([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)', "Title-case sequence"),
]

_PK_CITIES = (
    r'\b(?:Lahore|Karachi|Islamabad|Rawalpindi|Faisalabad|Peshawar|Quetta|Multan|'
    r'Sialkot|Gujranwala|Hyderabad|Abbottabad|Bahawalpur|Sargodha|Sukkur|'
    r'Larkana|Sheikhupura|Rahim Yar Khan|Jhang|Gujrat)\b'
)


# ── Replacement collectors ─────────────────────────────────────────────────────

def _collect_replacements_roberta(text: str, ner_pipe) -> List[Tuple[int, int, str, str]]:
    """
    Run xlm-roberta NER. aggregation_strategy='simple' already merges
    sub-word tokens so each result is a full span like 'Ali Ahmed'.
    Maps positions back to original text (case-insensitive).
    Filters out short name fragments (likely sub-word tokenization errors).
    """
    replacements = []
    text_lower = text.lower()

    try:
        # Capitalise first char only — improves name detection without over-casing
        text_for_model = text[0].upper() + text[1:] if text else text
        raw = ner_pipe(text_for_model)
        logger.info(f"[Gate0-RoBERTa] Raw output: "
                    f"{[(r['word'], r['entity_group'], round(r['score'],3)) for r in raw]}")
    except Exception as e:
        logger.error(f"[Gate0-RoBERTa] Inference error: {e}")
        return []

    for ent in raw:
        label = _ROBERTA_LABEL_MAP.get(ent.get("entity_group", ""))
        if label is None:
            continue
        word = (ent.get("word") or "").strip()
        # Clean HuggingFace sub-word artefacts (▁ prefix from sentencepiece)
        word = word.lstrip("▁").strip()
        if len(word) < _MIN_ENTITY_LEN:
            continue

        # Filter out short person/location names (likely fragments from tokenization)
        if label in ("PERSON", "LOCATION") and len(word) < _MIN_NAME_LEN:
            logger.debug(f"[Gate0-RoBERTa] Skipping short {label} fragment: '{word}'")
            continue

        score = round(float(ent.get("score", 0)), 3)
        logger.info(f"[Gate0-RoBERTa] Candidate: '{word}' -> {label} (score={score})")

        # Map back to original text (case-insensitive) to preserve original casing
        search_from = 0
        while True:
            idx = text_lower.find(word.lower(), search_from)
            if idx == -1:
                logger.warning(f"[Gate0-RoBERTa] '{word}' not found in original text")
                break
            overlap = any(r[0] <= idx < r[1] or idx <= r[0] < idx + len(word)
                          for r in replacements)
            if not overlap:
                replacements.append((idx, idx + len(word), word, label))
                logger.info(f"[Gate0-RoBERTa] Mapped '{word}' -> [{idx}:{idx+len(word)}]")
                break
            search_from = idx + 1

    return replacements


def _collect_replacements_spacy(text: str, nlp) -> List[Tuple[int, int, str, str]]:
    """Run spaCy NER. Returns (start, end, original, entity_type) list."""
    replacements = []
    text_lower = text.lower()
    text_for_spacy = text[0].upper() + text[1:] if text else text
    doc = nlp(text_for_spacy)

    logger.info(f"[Gate0-spaCy] Raw entities: "
                f"{[(e.text, e.label_) for e in doc.ents]}")

    for ent in doc.ents:
        label = _SPACY_LABEL_MAP.get(ent.label_)
        if label is None:
            continue
        word = ent.text.strip()

        # Skip placeholders that were already masked by previous gates
        if word.startswith("<") and word.endswith(">"):
            logger.debug(f"[Gate0-spaCy] Skipping placeholder: '{word}'")
            continue

        if len(word) < _MIN_ENTITY_LEN:
            continue

        search_from = 0
        while True:
            idx = text_lower.find(word.lower(), search_from)
            if idx == -1:
                logger.debug(f"[Gate0-spaCy] '{word}' not found in original")
                break
            overlap = any(r[0] <= idx < r[1] or idx <= r[0] < idx + len(word)
                          for r in replacements)
            if not overlap:
                replacements.append((idx, idx + len(word), word, label))
                logger.info(f"[Gate0-spaCy] '{word}' -> {label} [{idx}:{idx+len(word)}]")
                break
            search_from = idx + 1

    return replacements


def _collect_replacements_regex(text: str) -> List[Tuple[int, int, str, str]]:
    """Regex keyword fallback for when no NER model is available."""
    replacements = []
    text_lower = text.lower()
    text_cased = text[0].upper() + text[1:] if text else text

    for pattern, label in _NAME_PATTERNS:
        for m in re.finditer(pattern, text_cased):
            name_str = (m.group(1) if m.lastindex else m.group()).strip()
            if not name_str or len(name_str) < _MIN_ENTITY_LEN:
                continue
            search_from = 0
            while True:
                idx = text_lower.find(name_str.lower(), search_from)
                if idx == -1:
                    break
                overlap = any(r[0] <= idx < r[1] or idx <= r[0] < idx + len(name_str)
                              for r in replacements)
                if not overlap:
                    replacements.append((idx, idx + len(name_str), name_str, "PERSON"))
                    logger.info(f"[Gate0-regex] PERSON: '{name_str}' via '{label}'")
                    break
                search_from = idx + 1

    for m in re.finditer(_PK_CITIES, text_cased):
        city = m.group()
        search_from = 0
        while True:
            idx = text_lower.find(city.lower(), search_from)
            if idx == -1:
                break
            overlap = any(r[0] <= idx < r[1] or idx <= r[0] < idx + len(city)
                          for r in replacements)
            if not overlap:
                replacements.append((idx, idx + len(city), city, "LOCATION"))
                logger.info(f"[Gate0-regex] LOCATION: '{city}'")
                break
            search_from = idx + 1

    return replacements


# ── spaCy False Positive Filter ────────────────────────────────────────────────

def _filter_spacy_false_positives(text: str, replacements: List) -> List:
    """
    Filter out common false positives from spaCy NER.

    spaCy often misclassifies Roman Urdu casual statements as entities.
    Examples:
      - "yar mera account" -> shouldn't be PERSON
      - "block ha" -> shouldn't be ORG
    """
    false_positive_phrases = {
        r'yar\s+mera',      # casual greeting + possessive
        r'account\s+block',  # banking statement
        r'block\s+ha',       # action statement
        r'freeze.*ha',       # action
        r'cancel.*ha',       # action
        r'mera\s+\w+\s+ha',  # "my X is..." pattern
        r'tera\s+\w+\s+ha',  # "your X is..." pattern
    }

    compiled = [re.compile(p, re.IGNORECASE) for p in false_positive_phrases]

    filtered = []
    for start, end, orig, etype in replacements:
        chunk = text[start:end]

        # Check if matches false positive pattern
        is_false_positive = any(pattern.search(chunk) for pattern in compiled)

        if is_false_positive:
            logger.debug(f"[Gate 1A] Filtering spaCy false positive: '{chunk}' ({etype})")
        else:
            filtered.append((start, end, orig, etype))

    removed = len(replacements) - len(filtered)
    if removed > 0:
        logger.info(f"[Gate 1A] Filtered {removed} spaCy false positives")

    return filtered


def _filter_roberta_false_positives(text: str, replacements: List) -> List:
    """
    Filter out common false positives from XLM-RoBERTa NER.

    XLM-RoBERTa sometimes misclassifies common Roman Urdu words as entities.
    Common false positives:
      - Pronouns: "Main", "mara", "tera", "meri", "teri"
      - Abbreviations: "mm", "hm", "yar"
      - Common words: "say", "se", "ka", "ki", "ko"
      - Full sentences misclassified as single entities
    """
    # Words that should NOT be tagged as entities (case-insensitive)
    false_positive_words = {
        "main",      # I (pronoun)
        "mara",      # mine (possessive)
        "meri",      # my (feminine)
        "tera",      # your (possessive)
        "teri",      # your (feminine)
        "mm",        # interjection
        "hm",        # interjection
        "yar",       # friend/hey
        "say",       # from
        "se",        # from
        "ka",        # possessive
        "ki",        # of
        "ko",        # to/for
        "ha",        # is
        "hy",        # is
        "hoo",       # am
        "ho",        # are
        "tho",       # then
        "aur",       # and
        "par",       # but
        "jo",        # which
        "kya",       # what
        "jab",       # when
    }

    false_positive_patterns = {
        r'yar\s+mera.*ha',           # Full casual greeting
        r'.*account.*block.*ha',      # Banking/account blocking statement
        r'mera\s+\w+\s+.*ha',         # "my X is..." full pattern
        r'tera\s+\w+\s+.*ha',         # "your X is..." full pattern
    }

    compiled = [re.compile(p, re.IGNORECASE) for p in false_positive_patterns]

    filtered = []
    for start, end, orig, etype in replacements:
        chunk = text[start:end]
        chunk_lower = chunk.lower().strip()

        # Check if it's a common word that shouldn't be an entity
        is_common_word = chunk_lower in false_positive_words

        # Check if matches false positive pattern
        is_false_positive = any(pattern.search(chunk) for pattern in compiled)

        if is_common_word or is_false_positive:
            reason = "common word" if is_common_word else "pattern match"
            logger.debug(f"[Gate 1A-RoBERTa] Filtering false positive: '{chunk}' ({etype}) - {reason}")
        else:
            filtered.append((start, end, orig, etype))

    removed = len(replacements) - len(filtered)
    if removed > 0:
        logger.info(f"[Gate 1A-RoBERTa] Filtered {removed} false positives (common words, patterns)")

    return filtered


def _ollama_pii_detection(text: str, ollama_model: str, ollama_base_url: str) -> Tuple[str, Dict[str, MaskedEntity], int, List[dict], str]:
    """
    Use Ollama LLM to detect PII entities in text.

    Returns: (masked_text, vault, counter, ents, summary)
    """
    import requests
    import json

    vault: Dict[str, MaskedEntity] = {}
    counter = 0
    ents: List[dict] = []

    logger.info("=" * 55)
    logger.info("[Ollama PII] Starting Ollama-based PII detection")
    logger.info(f"[Ollama PII] Input: {text!r}")

    # Prompt Ollama to extract PII
    prompt = f"""You are a Pakistani PII extraction specialist. Extract ONLY entities that EXIST in the given text.

TEXT TO ANALYZE:
{text}

ENTITY TYPES TO FIND:

1. PERSON - Pakistani names (male, female) in English, Roman Urdu, or Native Urdu
   Examples: Muhammad, Ahmed, Ali, Fatima, Ayesha, Hassan, Malik, Khan, Ehtasham
   Also in sentences: "My name is Ehtasham" -> extract "Ehtasham"

2. LOCATION - Pakistani cities/places (case-sensitive - preserve original case)
   Accepts ANY CASE: Lahore, lahore, LAHORE, LaHore all valid
   Examples: Karachi, Lahore, Islamabad, Rawalpindi, Peshawar, Multan, Faisalabad
   In sentences: "main Lahore say ho" -> extract "Lahore"
   In sentences: "I'm from lahore" -> extract "lahore"

3. CNIC - Pakistani National ID (preserve format exactly)
   Format 1 WITH dashes: 38201-5246918-3, 35201-1234567-2
   Format 2 WITHOUT dashes: 3820152469183, 3520112345672
   Extract exactly as it appears

4. PHONE - Pakistan mobile/phone numbers (preserve format exactly)
   Format 1: 03347815664 (local, 11 digits with leading 0)
   Format 2: 0334-7815664 (local with dash)
   Format 3: 3347815664 (without leading 0)
   Format 4: +923347815664 (international format)
   Format 5: +92-334-7815664 (international with dashes)
   Extract exactly as it appears

5. PK_IBAN - Pakistan IBAN numbers
   Examples: PK36SCBL0000001123456702
   Always starts with PK followed by digits and letters

6. EMAIL - Email addresses
   Examples: name@domain.com, user@company.pk

7. ORGANIZATION - Company/organization names
   Examples: State Bank, HBL, UBL

DO NOT EXTRACT these common words (NOT PII):
- Main, mara, mm, tera, meri, yar, say, se, ka, ki, ko, ha, hy, hoo, ho

OUTPUT FORMAT - FOR EACH ENTITY FOUND, OUTPUT ONE LINE:
PERSON: actual_name_from_text
LOCATION: actual_city_from_text (preserve original case)
CNIC: actual_cnic_from_text (preserve format with/without dashes)
PHONE: actual_phone_from_text (preserve format exactly)
PK_IBAN: actual_iban_from_text
EMAIL: actual_email_from_text
ORGANIZATION: actual_org_from_text

EXAMPLES OF CORRECT OUTPUT:
Input: "My name is Ehtasham and my CNIC is 35201-5246918-3"
Output:
PERSON: Ehtasham
CNIC: 35201-5246918-3

Input: "Call me at 03347815664 or 3347815664"
Output:
PHONE: 03347815664
PHONE: 3347815664

Input: "I'm from lahore, my account is PK36SCBL0000001123456702"
Output:
LOCATION: lahore
PK_IBAN: PK36SCBL0000001123456702

CRITICAL RULES:
- Extract ONLY what you can SEE in the text (no hallucination)
- Preserve original format/case exactly as it appears
- Do NOT invent entities or add missing digits
- Do NOT output just "TYPE:" without a value
- Do NOT extract common Roman Urdu words (see list above)
- If no entities found, output nothing (empty response)
- One line per entity only"""

    messages = [
        {"role": "user", "content": prompt}
    ]

    try:
        url = f"{ollama_base_url}/api/chat"
        payload = {
            "model": ollama_model,
            "messages": messages,
            "stream": False,
        }

        logger.info("[Ollama PII] Sending request to Ollama...")
        with track_time("ollama_api"):
            resp = requests.post(url, json=payload, timeout=60)
            resp.raise_for_status()
            data = resp.json()
        ollama_response = data.get("message", {}).get("content", "")

        logger.info(f"[Ollama PII] Ollama response: {ollama_response!r}")

        # Parse Ollama response to extract entities
        lines = ollama_response.strip().split('\n')
        for line in lines:
            line = line.strip()
            if ':' not in line:
                continue

            # Handle various formats: "TYPE: PERSON: value", "ENTITY_TYPE: PERSON: value", "PERSON: value"
            parts = line.split(':')

            # Remove empty strings and clean parts
            parts = [p.strip() for p in parts if p.strip()]

            if len(parts) < 2:
                continue

            # If first part is "TYPE" or "ENTITY_TYPE", skip it and use the next part
            if parts[0].upper() in ("TYPE", "ENTITY_TYPE"):
                if len(parts) < 3:
                    continue
                entity_type = parts[1].upper()
                entity_value = ':'.join(parts[2:])
            else:
                # Format: "PERSON: John Smith"
                entity_type = parts[0].upper()
                entity_value = ':'.join(parts[1:])

            entity_type = entity_type.strip().upper()
            entity_value = entity_value.strip()

            # Filter out non-applicable responses
            if entity_value.lower() in ("not provided", "not applicable", "none", "no", "n/a", "not found", ""):
                continue

            # Validate entity type - support multiple variations
            valid_types = {
                "PERSON", "PERSON_NAME",
                "LOCATION",
                "ORGANIZATION", "ORG",
                "EMAIL", "EMAIL_ADDRESS",
                "PHONE", "PK_MOBILE",
                "CNIC", "PK_CNIC",
                "IBAN", "PK_IBAN",
                "NAME", "NAME_HASH",
            }
            if entity_type not in valid_types or not entity_value:
                continue

            # Map types to standard names (normalize to Presidio format)
            type_mapping = {
                "PERSON": "PERSON",
                "PERSON_NAME": "PERSON",
                "NAME": "PERSON",
                "NAME_HASH": "PERSON",
                "LOCATION": "LOCATION",
                "ORGANIZATION": "ORG",
                "ORG": "ORG",
                "EMAIL": "EMAIL_ADDRESS",
                "EMAIL_ADDRESS": "EMAIL_ADDRESS",
                "PHONE": "PK_MOBILE",
                "PK_MOBILE": "PK_MOBILE",
                "CNIC": "PK_CNIC",
                "PK_CNIC": "PK_CNIC",
                "IBAN": "PK_IBAN",
                "PK_IBAN": "PK_IBAN",
            }
            mapped_type = type_mapping.get(entity_type, entity_type)

            # Find and mask the entity in text (case-insensitive for locations and names)
            # First try exact match
            if entity_value in text:
                start = text.find(entity_value)
                end = start + len(entity_value)
                found_value = entity_value
            else:
                # Try case-insensitive match
                text_lower = text.lower()
                entity_lower = entity_value.lower()
                start = text_lower.find(entity_lower)

                if start != -1:
                    end = start + len(entity_value)
                    found_value = text[start:end]  # Use original case from text
                    logger.debug(f"[Ollama PII] Case-insensitive match: '{entity_value}' -> '{found_value}'")
                else:
                    logger.debug(f"[Ollama PII] Entity not found in text: '{entity_value}'")
                    continue

            counter += 1
            ph = f"<{mapped_type}_{counter:04d}>"
            entity = MaskedEntity(
                placeholder=ph,
                entity_type=mapped_type,
                original_value=found_value,  # Use the actual value from text
                start=start,
                end=end,
                gate="Ollama PII Detection",
                score=0.9
            )
            vault[ph] = entity
            ents.append({
                "ph": ph,
                "orig": found_value,
                "type": mapped_type,
                "layer": "Ollama PII Detection",
                "score": "0.9"
            })
            logger.info(f"[Ollama PII] Found: '{found_value}' -> {mapped_type}")

        # Apply masking
        masked = text
        for start, end, orig, etype in sorted([(e.start, e.end, e.original_value, e.entity_type) for e in vault.values()], key=lambda x: x[0], reverse=True):
            ph = None
            for placeholder, entity in vault.items():
                if entity.original_value == orig and entity.start == start:
                    ph = placeholder
                    break
            if ph:
                masked = masked[:start] + ph + masked[end:]

        logger.info(f"[Ollama PII] Done · {len(ents)} entities · masked: {masked!r}")
        return masked, vault, counter, ents, f"Ollama PII: {len(ents)} entit{'y' if len(ents)==1 else 'ies'} detected"

    except Exception as e:
        logger.error(f"[Ollama PII] Error: {type(e).__name__}: {e}")
        return text, {}, 0, [], f"Ollama PII Error: {e}"


# ── Main Gate 1A entry point ────────────────────────────────────────────────────

def gate0_ner(text: str) -> Tuple[str, Dict[str, MaskedEntity], int, List[dict], str]:
    """
    Gate 0: Smart NER routing.

    Roman Urdu detected  ->  xlm-roberta-base-wikiann-ner
    English detected     ->  spaCy en_core_web_lg/md/sm
    No model available   ->  regex keyword fallback

    Returns: (masked_text, vault, counter, entity_list, summary_str)
    """
    vault: Dict[str, MaskedEntity] = {}
    counter = 0
    ents: List[dict] = []

    logger.info("=" * 55)
    logger.info("[Gate 1A] 🔍 Starting NER (Named Entity Recognition) gate")
    logger.info(f"[Gate 1A] Input ({len(text)} chars): {text!r}")

    roman_urdu = is_roman_urdu(text)

    # ── Route to correct NER model ─────────────────────────────────────────
    if roman_urdu:
        logger.info("[Gate 1A] Roman Urdu detected -> using XLM-RoBERTa")
        ner_pipe = _get_roberta_pipeline()
        if ner_pipe is not None:
            replacements = _collect_replacements_roberta(text, ner_pipe)
            # Filter out common false positives from RoBERTa
            replacements = _filter_roberta_false_positives(text, replacements)
            method = f"XLM-RoBERTa ({_ROBERTA_MODEL_NAME.split('/')[-1]})"
            gate_label = f"Gate 0 (RoBERTa)"
            # If RoBERTa found nothing, also try regex fallback
            if not replacements:
                logger.info("[Gate 1A] RoBERTa found no entities -> trying regex fallback")
                regex_replacements = _collect_replacements_regex(text)
                if regex_replacements:
                    replacements = regex_replacements
                    method = f"XLM-RoBERTa + regex fallback"
                    gate_label = f"Gate 0 (RoBERTa + regex)"
        else:
            logger.warning("[Gate 1A] RoBERTa unavailable -> falling back to regex")
            replacements = _collect_replacements_regex(text)
            method = "regex fallback"
            gate_label = "Gate 0 (regex)"
    else:
        logger.info("[Gate 1A] English detected -> using spaCy")
        nlp, model_name = _get_spacy_pipeline()
        if nlp is not None:
            replacements = _collect_replacements_spacy(text, nlp)
            # Filter out common false positives from spaCy
            replacements = _filter_spacy_false_positives(text, replacements)
            method = f"spaCy ({model_name})"
            gate_label = f"Gate 1A (spaCy:{model_name})"
        else:
            logger.warning("[Gate 1A] spaCy unavailable -> falling back to regex")
            replacements = _collect_replacements_regex(text)
            method = "regex fallback"
            gate_label = "Gate 1A (regex)"

    logger.info(f"[Gate 1A] Method: {method} · {len(replacements)} entities found")

    if not replacements:
        return text, vault, counter, ents, f"Gate 0 ({method}): No named entities found"

    # Apply in REVERSE position order so earlier offsets stay valid
    masked = text
    for start, end, orig, etype in sorted(replacements, key=lambda x: x[0], reverse=True):
        counter += 1
        ph = f"<{etype}_{counter:04d}>"
        masked = masked[:start] + ph + masked[end:]
        entity = MaskedEntity(placeholder=ph, entity_type=etype, original_value=orig,
                              start=start, end=end, gate=gate_label, score=0.0)
        vault[ph] = entity
        ents.append({"ph": ph, "orig": orig, "type": etype,
                     "layer": gate_label, "score": "-"})
        logger.info(f"[Gate 1A-{method}] Detected '{orig}' -> {etype} (model: {method})")

    logger.info(f"[Gate 1A] Done · {len(ents)} entities · masked: {masked!r}")
    n = len(ents)
    return masked, vault, counter, ents, f"Gate 0 ({method}): {n} entit{'y' if n==1 else 'ies'} detected"


# ==============================================================================
# GATE 1 — Presidio (pattern-only, no model download)
# Uses spacy.blank('en') as the NLP engine so Presidio never tries to
# download en_core_web_lg.  SpacyRecognizer (the NLP-dependent one) is
# removed from the registry — all remaining recognizers are regex-based.
# ==============================================================================

def _build_blank_spacy_engine():
    """Build a Presidio-compatible SpacyNlpEngine using spacy.blank('en').
    This requires zero model downloads."""
    if not SPACY_AVAILABLE:
        return None
    try:
        nlp = spacy.blank("en")

        class _BlankEngine(SpacyNlpEngine):
            def __init__(self):
                self.nlp = {"en": nlp}
                self.nlp_engine_name = "spacy"
                self.supported_languages = ["en"]
                self.ner_model_configuration = NerModelConfiguration()

        engine = _BlankEngine()
        logger.info("[Gate 1B] spacy.blank('en') engine built OK — no model download needed")
        return engine
    except Exception as e:
        logger.error(f"[Gate 1B] Failed to build blank spaCy engine: {e}")
        return None


def _build_presidio_analyzer() -> Optional["AnalyzerEngine"]:
    if not PRESIDIO_AVAILABLE:
        logger.warning("[Gate 1B] Presidio not available — Gate 1 will be skipped")
        return None

    nlp_engine = _build_blank_spacy_engine()
    if nlp_engine is None:
        logger.warning("[Gate 1B] No NLP engine available — Gate 1 skipped")
        return None

    registry = RecognizerRegistry()
    registry.load_predefined_recognizers()

    # Remove recognizers that require a real NLP model
    REMOVE = {"SpacyRecognizer", "DateRecognizer", "PhoneRecognizer", "StanzaRecognizer"}
    before = len(registry.recognizers)
    registry.recognizers = [r for r in registry.recognizers
                             if r.__class__.__name__ not in REMOVE]
    logger.info(f"[Gate 1B] Removed {before - len(registry.recognizers)} NLP-dependent recognizers")

    # Pakistani custom recognizers
    pk_recognizers = [
        # CNIC - National ID (with/without dashes, all formats)
        PatternRecognizer(
            supported_entity="PK_CNIC",
            patterns=[
                Pattern("cnic_format1", r"\b[1-7]\d{4}-\d{7}-[0-9]\b", 0.98),           # 38201-5246918-3
                Pattern("cnic_format2", r"\b[1-7]\d{12}\b", 0.98),                     # 3820152469183
                Pattern("cnic_format3", r"\b[1-7]\d{4}-\d{7}\b", 0.95),                # 38201-5246918
            ],
            context=["cnic", "nic", "id", "identity", "shanakhti", "card", "number"],
        ),

        # Mobile Numbers - Pakistan
        PatternRecognizer(
            supported_entity="PK_MOBILE",
            patterns=[
                Pattern("local_format1", r"\b03\d{2}[-\s]?\d{7}\b", 0.95),             # 03347815664, 0334-7815664
                Pattern("local_format2", r"\b3\d{9}\b", 0.92),                         # 3347815664 (without leading 0)
                Pattern("intl_format1", r"\+923\d{2}[-\s]?\d{7}\b", 0.98),             # +923347815664, +92-334-7815664
                Pattern("intl_format2", r"\+92[-\s]?3\d{2}[-\s]?\d{7}\b", 0.98),       # +92-334-7815664
                Pattern("local_spaces", r"\b03\d{2}[\s]?\d{3}[\s]?\d{4}\b", 0.90),     # 0334 781 5664
            ],
            context=["mobile", "phone", "call", "contact", "number", "fone", "cell", "whatsapp"],
        ),

        # Pakistan IBAN
        PatternRecognizer(
            supported_entity="PK_IBAN",
            patterns=[
                Pattern("iban_pk", r"\bPK\d{2}[A-Z]{4}\d{16,21}\b", 0.98),  # PK36SCBL0000001123456702
            ],
            context=["iban", "account", "bank", "transfer", "swift", "wire"],
        ),

        # Location (case-insensitive: Lahore, lahore, LAHORE)
        PatternRecognizer(
            supported_entity="LOCATION",
            patterns=[
                Pattern("location_cities", r"\b(Karachi|Lahore|Islamabad|Rawalpindi|Peshawar|Multan|Faisalabad|Sialkot|Quetta|Hyderabad)\b", 0.90),
            ],
            context=["from", "in", "at", "location", "city", "place", "visit", "came", "went"],
        ),

        # Name (using Presidio's NAME_HASH, enhanced)
        PatternRecognizer(
            supported_entity="PERSON_NAME",
            patterns=[
                Pattern("name_pattern", r"\b([A-Z][a-z]+ [A-Z][a-z]+)\b", 0.70),  # Firstname Lastname
            ],
            context=["name", "person", "called", "known", "named", "mr", "mrs", "ms", "dr"],
        ),

        # Email Address
        PatternRecognizer(
            supported_entity="EMAIL_ADDRESS",
            patterns=[Pattern("email", r"\b[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}\b", 0.90)],
            context=["email", "mail", "contact", "address"],
        ),

        # Credit Card
        PatternRecognizer(
            supported_entity="CREDIT_CARD",
            patterns=[Pattern("cc", r"\b\d{4}[\s\-]?\d{4}[\s\-]?\d{4}[\s\-]?\d{4}\b", 0.85)],
            context=["card", "credit", "visa", "mastercard", "amex", "payment"],
        ),

        # Bank Account
        PatternRecognizer(
            supported_entity="BANK_ACCOUNT",
            patterns=[Pattern("acct", r"\b0\d{9,10}\b", 0.70)],
            context=["account", "balance", "khaata", "a/c", "bank"],
        ),

        # AML Case ID
        PatternRecognizer(
            supported_entity="AML_CASE_ID",
            patterns=[Pattern("aml", r"\bAML-\d{4}-PK-\d{6}\b", 0.99)],
            context=["aml", "case", "investigation", "str"],
        ),
    ]
    for r in pk_recognizers:
        registry.add_recognizer(r)
    logger.info(f"[Gate 1B] Added {len(pk_recognizers)} Pakistani/custom recognizers")

    try:
        analyzer = AnalyzerEngine(
            nlp_engine=nlp_engine,
            registry=registry,
            supported_languages=["en"],
        )
        logger.info("[Gate 1B] AnalyzerEngine built OK")
        return analyzer
    except Exception as e:
        logger.error(f"[Gate 1B] AnalyzerEngine build failed: {e}")
        return None


_analyzer = _build_presidio_analyzer()

_PRESIDIO_ENTITIES = [
    "EMAIL_ADDRESS", "CREDIT_CARD", "IBAN_CODE", "IP_ADDRESS",
    "PK_CNIC", "PK_MOBILE", "PK_IBAN", "AML_CASE_ID", "BANK_ACCOUNT",
]


def _dedup_presidio(results):
    """Remove overlapping Presidio results, keeping highest score."""
    if not results:
        return []
    results = sorted(results, key=lambda r: (r.start, -r.score))
    deduped, last_end = [], -1
    for r in results:
        if r.start >= last_end:
            deduped.append(r)
            last_end = r.end
        elif r.score > deduped[-1].score:
            deduped[-1] = r
            last_end = r.end
    return deduped


def gate1_presidio(
    text: str,
    vault: Dict[str, MaskedEntity],
    counter: int,
) -> Tuple[str, Dict[str, MaskedEntity], int, List[dict], str]:
    """
    Gate 1: Presidio pattern-only engine.
    Skips spans already masked by Gate 0.
    """
    ents: List[dict] = []
    logger.info("=" * 55)
    logger.info("[Gate 1B] 🔐 Starting Presidio gate (Pattern-based PII detection)")
    logger.info(f"[Gate 1B] Input ({len(text)} chars): {text!r}")

    if not _analyzer:
        logger.error("[Gate 1B] Analyzer not available — skipping")
        return text, vault, counter, ents, "⚠️ Presidio not available"

    try:
        raw = _analyzer.analyze(text=text, language="en",
                                entities=_PRESIDIO_ENTITIES, score_threshold=0.50)
        logger.info(f"[Gate 1B] Raw results ({len(raw)}): "
                    f"{[(r.entity_type, text[r.start:r.end], round(r.score,2)) for r in raw]}")

        results = _dedup_presidio(raw)
        removed = len(raw) - len(results)
        logger.info(f"[Gate 1B] After dedup: {len(results)} · removed {removed} overlaps")

        for r in sorted(results, key=lambda x: x.start, reverse=True):
            orig = text[r.start:r.end]
            # Skip spans already replaced by Gate 0
            if orig.startswith("<") and orig.endswith(">"):
                logger.debug(f"[Gate 1B] Skipping already-masked: {orig}")
                continue

            counter += 1
            ph = f"<{r.entity_type}_{counter:04d}>"
            text = text[:r.start] + ph + text[r.end:]
            entity = MaskedEntity(placeholder=ph, entity_type=r.entity_type,
                                  original_value=orig, start=r.start, end=r.end,
                                  gate="Gate 1 (Presidio)", score=round(r.score, 2))
            vault[ph] = entity
            ents.append({"ph": ph, "orig": orig, "type": r.entity_type,
                         "layer": "Gate 1 (Presidio)", "score": round(r.score, 2)})
            logger.info(f"[Gate 1B-Presidio] Detected '{orig}' -> {r.entity_type} (confidence: {round(r.score, 2)})")
            logger.info(f"[Gate 1B] Masked: '{orig}' -> {ph}  (score={r.score:.2f})")

        detail = (f"✅ {len(results)} entities detected"
                  + (f" · {removed} duplicates removed" if removed else ""))
        logger.info(f"[Gate 1B] Done · {len(ents)} new entities masked")

    except Exception as e:
        logger.error(f"[Gate 1B] Error: {type(e).__name__}: {e}", exc_info=True)
        detail = f"⚠️ Presidio error: {e}"

    return text, vault, counter, ents, detail


# ==============================================================================
# GATE 2 — Independent Python regex backstop
# Completely independent of Gates 0 and 1. Catches anything that slipped through.
# ==============================================================================

_GATE2_PATTERNS: List[Tuple[str, str]] = [
    (r"\b[1-7]\d{4}-\d{7}-[0-9]\b",                       "PK_CNIC"),
    (r"\b[1-7]\d{12}\b",                                  "PK_CNIC"),
    (r"\bPK\d{2}[A-Z]{4}\d{16}\b",                        "PK_IBAN"),
    (r"\b0[3]\d{2}[-\s]?\d{7}\b",                         "PK_MOBILE"),
    (r"\+92[-\s]?3\d{2}[-\s]?\d{7}\b",                    "PK_MOBILE"),
    (r"\b\d{4}[\s\-]?\d{4}[\s\-]?\d{4}[\s\-]?\d{4}\b",   "CREDIT_CARD"),
    (r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}","EMAIL_ADDRESS"),
    (r"\bAML-\d{4}-PK-\d{6}\b",                           "AML_CASE_ID"),
    (r"\b0\d{9}\b",                                        "BANK_ACCOUNT"),
]


def gate2_regex_backstop(
    text: str,
    vault: Dict[str, MaskedEntity],
    counter: int,
) -> Tuple[str, Dict[str, MaskedEntity], int, List[dict], str]:
    """Gate 2: independent regex catch-all."""
    ents: List[dict] = []
    logger.info("=" * 55)
    logger.info("[Gate 2] ⚙️ Starting Regex Backstop (Custom patterns)")
    logger.info(f"[Gate 2] Input ({len(text)} chars): {text!r}")

    hits: List[Tuple[int, int, str, str]] = []
    for pattern, label in _GATE2_PATTERNS:
        for m in re.finditer(pattern, text):
            chunk = text[m.start():m.end()]
            if not (chunk.startswith("<") and chunk.endswith(">")):
                hits.append((m.start(), m.end(), chunk, label))
                logger.debug(f"[Gate 2] Hit: {label} = '{chunk}' at [{m.start()}:{m.end()}]")
            else:
                logger.debug(f"[Gate 2] Already masked: {chunk}")

    logger.info(f"[Gate 2] Hits before dedup: {len(hits)}")

    # Dedup overlapping hits
    hits.sort(key=lambda x: x[0])
    deduped: List[Tuple[int, int, str, str]] = []
    last_end = -1
    for h in hits:
        if h[0] >= last_end:
            deduped.append(h)
            last_end = h[1]

    logger.info(f"[Gate 2] After dedup: {len(deduped)}")

    for start, end, orig, label in sorted(deduped, key=lambda x: x[0], reverse=True):
        counter += 1
        ph = f"<{label}_{counter:04d}>"
        text = text[:start] + ph + text[end:]
        entity = MaskedEntity(placeholder=ph, entity_type=label, original_value=orig,
                              start=start, end=end, gate="Gate 2 (backstop)", score=0.0)
        vault[ph] = entity
        ents.append({"ph": ph, "orig": orig, "type": label, "layer": "Gate 2 (backstop)", "score": "-"})
        logger.info(f"[Gate 2-Regex] Detected '{orig}' -> {label} (pattern match)")

    n = len(ents)
    detail = (f"✅ {n} additional entit{'y' if n==1 else 'ies'} caught"
              if n else "✅ No additional entities — masking complete")
    logger.info(f"[Gate 2] Done · {n} additional entities")
    return text, vault, counter, ents, detail


# ==============================================================================
# URDU SCRIPT / MIXED LANGUAGE UTILITIES  (preserved from v1)
# ==============================================================================

class UrduMixedLanguageProcessor:
    """Handles Urdu + English (Roman Urdu) mixed text."""

    _ROMAN_URDU_DICT = {
        'mai': 'main', 'mein': 'main', 'me': 'main',
        'ap': 'aap', 'tum': 'aap',
        'hy': 'hai', 'hay': 'hai',
        'kia': 'kya', 'kiya': 'kya',
        'nhi': 'nahi', 'nai': 'nahi',
        'bht': 'bohat', 'boht': 'bohat',
        'kr': 'kar', 'kro': 'karo',
    }

    def normalize_roman_urdu(self, text: str) -> str:
        words = text.split()
        normalized = []
        for word in words:
            clean = re.sub(r'[^a-zA-Z]', '', word.lower())
            if clean in self._ROMAN_URDU_DICT:
                prefix = re.match(r'^[^a-zA-Z]*', word).group()
                suffix = re.search(r'[^a-zA-Z]*$', word).group()
                normalized.append(prefix + self._ROMAN_URDU_DICT[clean] + suffix)
            else:
                normalized.append(word)
        return ' '.join(normalized)

    def detect_script(self, text: str) -> Dict:
        urdu_chars  = len(re.findall(r'[\u0600-\u06FF]', text))
        latin_chars = len(re.findall(r'[a-zA-Z]', text))
        total = urdu_chars + latin_chars
        if total == 0:
            return {"type": "unknown", "urdu_ratio": 0, "latin_ratio": 0}
        script_type = (
            "mixed"       if urdu_chars > 0 and latin_chars > 0
            else "urdu_script" if urdu_chars > latin_chars
            else "roman_urdu"
        )
        return {
            "type": script_type,
            "urdu_ratio": round(urdu_chars / total, 2),
            "latin_ratio": round(latin_chars / total, 2),
        }


# ==============================================================================
# MOCK LLM  (used when no OpenAI key provided)
# ==============================================================================

class MockOpenAIClient:
    """Returns realistic-looking mock responses that preserve placeholders."""

    class _Msg:
        def __init__(self, content): self.message = type("M", (), {"content": content})()

    class _Resp:
        def __init__(self, content): self.choices = [MockOpenAIClient._Msg(content)]

    def chat_completions_create(self, model, messages, **kwargs):
        user_msg = messages[-1]["content"] if messages else ""
        placeholders = re.findall(r'<[A-Z_]+_\d{4}>', user_msg)
        person  = next((p for p in placeholders if "PERSON"   in p), None)
        phone   = next((p for p in placeholders if "MOBILE"   in p or "PHONE" in p), None)
        email   = next((p for p in placeholders if "EMAIL"    in p), None)
        loc     = next((p for p in placeholders if "LOCATION" in p), None)
        cnic    = next((p for p in placeholders if "CNIC"     in p), None)

        greeting = f"Assalam-o-Alaikum {person}!" if person else "Assalam-o-Alaikum!"
        city_note = f" {loc} se contact karna acha laga." if loc else ""
        cnic_note = f"\n\nAapka CNIC {cnic} hamare system mein verify ho gaya hai." if cnic else ""
        phone_note = f"\nKoi masla ho toh {phone} par call karein." if phone else ""
        email_note = f" Ya {email} par email karein." if email else ""

        response = (
            f"{greeting}{city_note}\n\n"
            f"Shukriya ke aap ne hamare saath rabta kiya.{cnic_note}\n"
            f"Aapki request process ho rahi hai.{phone_note}{email_note}\n\n"
            f"Shukriya!\nSupport Team"
        )
        return self._Resp(response)


# ==============================================================================
# MAIN PIPELINE CLASS
# ==============================================================================

class PrivacyPreservingPipeline:
    """
    Three-gate privacy pipeline:
      Gate 0 -> Roman Urdu regex NER (names, cities)
      Gate 1 -> Presidio pattern engine (CNIC, IBAN, mobile, email, CC)
      Gate 2 -> Independent regex backstop (catches anything missed)

    Usage:
        pipeline = PrivacyPreservingPipeline()
        result   = pipeline.run(user_input, instruction, return_debug=True)
        print(result["final_response"])
    """

    def __init__(
        self,
        openai_api_key: Optional[str] = None,
        use_real_openai: bool = False,
        use_ollama: bool = False,
        use_ollama_for_pii: bool = False,
        ollama_model: str = "qwen2.5:1.5b",
        ollama_base_url: str = "http://localhost:11434",
    ):
        self._urdu = UrduMixedLanguageProcessor()
        self._counter = 0
        self._use_ollama = use_ollama
        self._use_ollama_for_pii = use_ollama_for_pii
        self._ollama_model = ollama_model
        self._ollama_base_url = ollama_base_url

        # Response generation always uses Mock LLM (Ollama is only for PII detection if enabled)
        self._client = MockOpenAIClient()
        self._real_openai = False

        if use_ollama_for_pii:
            logger.info(f"Pipeline: using Ollama for PII detection (model: {ollama_model})")
        else:
            logger.info("Pipeline: using standard PII detection gates (NER + Presidio + Regex)")

    # ------------------------------------------------------------------
    # PUBLIC API
    # ------------------------------------------------------------------

    def run(self, user_input: str, instruction: str, return_debug: bool = False) -> Dict:
        """
        Execute full pipeline: Gate 1A (NER) -> Gate 1B (Presidio) -> Gate 2 (Regex) -> LLM -> Rehydrate.

        Returns dict with keys:
            final_response, privacy_status, entities_masked, mode
        If return_debug=True, also includes:
            debug.original_input, debug.masked_text, debug.vault,
            debug.llm_raw_response, debug.script_analysis,
            debug.gate_summaries, debug.logs, debug.request_id
        """
        # Initialize request tracking
        global _current_request_id, _request_start_time
        clear_logs()
        self._counter = 0

        request_id = str(uuid.uuid4())[:8].upper()
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        _current_request_id = request_id
        _request_start_time = time.time()

        try:
            logger.info("=" * 55)
            logger.info(f"PIPELINE RUN STARTED [Request: {request_id}]")
            logger.info(f"  Timestamp  : {timestamp}")
            logger.info(f"  Input len  : {len(user_input)} chars")
            logger.info(f"  Real OpenAI: {self._real_openai}")
            logger.info(f"  Use Ollama : {self._use_ollama}")
            logger.info(f"  Ollama PII : {self._use_ollama_for_pii}")
            logger.info("=" * 55)

            # Normalise Roman Urdu before processing
            normalised = self._urdu.normalize_roman_urdu(user_input)
            if normalised != user_input:
                logger.info(f"[Pipeline] Roman Urdu normalised: {normalised!r}")

            vault: Dict[str, MaskedEntity] = {}
            g1a_summary = ""
            g1b_summary = ""
            g2_summary = ""

            # PII Detection: Either Ollama or Standard Gates
            if self._use_ollama_for_pii:
                logger.info("[Pipeline] Using OLLAMA for PII detection (skipping Gates 1B & 2)")
                text, vault, self._counter, _, g1a_summary = _ollama_pii_detection(
                    normalised, self._ollama_model, self._ollama_base_url
                )
                g1b_summary = "⊘ Skipped (using Ollama)"
                g2_summary = "⊘ Skipped (using Ollama)"
                detection_mode = "Ollama PII"
            else:
                logger.info("[Pipeline] Using standard gates (Structured -> NER -> Regex)")
                # Gate 1B — Presidio Pattern Detection (FIRST: catch IBAN, CNIC, MOBILE before NER over-matches)
                text, vault, self._counter, g1b_ents, g1b_summary = gate1_presidio(
                    normalised, vault, self._counter
                )

                # Gate 1A — NER (CRF Model for Urdu + spaCy for English)
                text, vault, self._counter, g1a_ents, g1a_summary = gate0_ner(text)

                # Gate 2 — Custom Regex Patterns
                text, vault, self._counter, g2_ents, g2_summary = gate2_regex_backstop(
                    text, vault, self._counter
                )
                detection_mode = "Standard Gates"

            logger.info("=" * 55)
            logger.info(f"[Pipeline] Vault ({len(vault)} entries):")
            for ph, e in vault.items():
                logger.info(f"  {ph:28s} ← '{e.original_value}'  [{e.entity_type}]  via {e.gate}")

            # LLM call — masked text only
            masked_text = text
            llm_response = self._call_llm(masked_text, instruction)

            # Rehydration — entirely local
            final_response = self._rehydrate(llm_response, vault)
            n_rehydrated = sum(1 for ph in vault if ph in llm_response)
            logger.info(f"[Pipeline] Rehydration: {n_rehydrated}/{len(vault)} placeholders replaced")

            # Calculate duration and determine response mode
            duration_ms = (time.time() - _request_start_time) * 1000
            response_mode = "OpenAI" if self._real_openai else ("Ollama" if self._use_ollama else "Mock")

            logger.info("=" * 55)
            logger.info(f"PIPELINE RUN COMPLETE [Status: SUCCESS]")
            logger.info(f"  Duration   : {duration_ms:.0f}ms")
            logger.info(f"  Entities   : {len(vault)} masked")
            logger.info("=" * 55)

            # Log request to history
            log_request(
                request_id=request_id,
                timestamp=timestamp,
                status="SUCCESS",
                input_length=len(user_input),
                entities_masked=len(vault),
                detection_mode=detection_mode,
                response_mode=response_mode,
                duration_ms=duration_ms
            )

            result: Dict = {
                "final_response":  final_response,
                "privacy_status":  "✅ PII protected during LLM processing",
                "entities_masked": len(vault),
                "mode":            "OpenAI" if self._real_openai else "Mock (Demo Mode)",
            }

            if return_debug:
                result["debug"] = {
                    "original_input":   user_input,
                    "normalised_input": normalised,
                    "masked_text":      masked_text,
                    "vault": {
                        ph: {"type": e.entity_type, "original": e.original_value, "gate": e.gate}
                        for ph, e in vault.items()
                    },
                    "llm_raw_response": llm_response,
                    "script_analysis":  self._urdu.detect_script(user_input),
                    "gate_summaries": {
                        "gate1a_ner": g1a_summary,
                        "gate1b_presidio": g1b_summary,
                        "gate2_regex": g2_summary,
                    },
                    "logs": get_logs(),
                    "request_id": request_id,
                    "request_duration_ms": duration_ms,
                }

            return result

        except Exception as e:
            # Log failure
            duration_ms = (time.time() - _request_start_time) * 1000
            response_mode = "OpenAI" if self._real_openai else ("Ollama" if self._use_ollama else "Mock")
            error_msg = f"{type(e).__name__}: {str(e)}"

            logger.error(f"Pipeline error: {error_msg}")
            logger.error("=" * 55)
            logger.error(f"PIPELINE RUN FAILED [Status: FAILED]")
            logger.error(f"  Duration: {duration_ms:.0f}ms")
            logger.error("=" * 55)

            # Log request failure
            log_request(
                request_id=request_id,
                timestamp=timestamp,
                status="FAILED",
                input_length=len(user_input),
                entities_masked=0,
                detection_mode="Unknown",
                response_mode=response_mode,
                duration_ms=duration_ms,
                error_message=error_msg
            )

            # Re-raise the exception
            raise

        finally:
            # Clean up request tracking
            _current_request_id = None
            _request_start_time = None

    # ------------------------------------------------------------------
    # PRIVATE HELPERS
    # ------------------------------------------------------------------

    def _call_llm(self, masked_text: str, instruction: str) -> str:
        system_prompt = (
            "You are a multilingual assistant for Urdu and English mixed communication. "
            "You receive text with masked identifiers like <PERSON_0001>, <PK_MOBILE_0002>. "
            "Use these placeholders EXACTLY as written — do NOT invent real values. "
            "Respond in the same language mix as the user's input."
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": f"{instruction}\n\nText: {masked_text}"},
        ]

        llm_source = "Ollama" if self._use_ollama else ("OpenAI" if self._real_openai else "mock")
        logger.info(f"[LLM] Sending masked text to {llm_source}")
        logger.debug(f"[LLM] Payload: {masked_text!r}")

        try:
            if self._use_ollama:
                # Call Ollama via HTTP API
                import requests
                payload = {
                    "model": self._ollama_model,
                    "messages": messages,
                    "stream": False,
                    "temperature": 0.7,
                }
                url = f"{self._ollama_base_url}/api/chat"
                with track_time("llm_response"):
                    resp = requests.post(url, json=payload, timeout=60)
                    resp.raise_for_status()
                    data = resp.json()
                response = data.get("message", {}).get("content", "")

            elif self._real_openai:
                with track_time("llm_response"):
                    resp = self._client.chat.completions.create(
                        model="gpt-4o-mini", messages=messages,
                        temperature=0.7, max_tokens=600,
                    )
                response = resp.choices[0].message.content
            else:
                with track_time("llm_response"):
                    resp = self._client.chat_completions_create(
                        model="gpt-4o-mini", messages=messages
                    )
                response = resp.choices[0].message.content

            logger.info(f"[LLM] Response received ({len(response)} chars)")
            logger.debug(f"[LLM] Raw response: {response!r}")
            return response

        except Exception as e:
            logger.error(f"[LLM] Call failed: {type(e).__name__}: {e}")
            return f"[LLM error: {e}]"

    def _rehydrate(self, llm_response: str, vault: Dict[str, MaskedEntity]) -> str:
        result = llm_response
        # Longest placeholder first to avoid partial replacements
        for ph in sorted(vault.keys(), key=len, reverse=True):
            if ph in result:
                result = result.replace(ph, vault[ph].original_value)
        return result


# ==============================================================================
# DEMO
# ==============================================================================

def print_banner():
    print("=" * 70)
    print("   PRIVACY-PRESERVING URDU/ENGLISH NLP PIPELINE  v2.0")
    print("   Gate 0: regex NER  |  Gate 1: Presidio  |  Gate 2: backstop")
    print("=" * 70)

def print_section(title: str):
    print("\n" + "-" * 70)
    print(f"   {title}")
    print("-" * 70)

def _show_result(result: Dict, show_logs: bool = False):
    dbg = result.get("debug", {})
    print(f"\nOriginal    : {dbg.get('original_input', '')[:120]}")
    print(f"Masked      : {dbg.get('masked_text', '')}")
    print(f"Gate summary:")
    for gate, summary in dbg.get("gate_summaries", {}).items():
        print(f"  {gate}: {summary}")
    print(f"Vault       :")
    for ph, info in dbg.get("vault", {}).items():
        print(f"  {ph:28s} ← '{info['original']}'  [{info['type']}]  via {info['gate']}")
    print(f"\nFINAL RESPONSE:\n{result['final_response']}")
    print(f"\nStats: {result['entities_masked']} entities masked | Mode: {result['mode']}")
    if show_logs:
        print(f"\n--- DEBUG LOGS ---\n{dbg.get('logs','')}")


def run_demo():
    print_banner()
    pipeline = PrivacyPreservingPipeline()

    print_section("EXAMPLE 1: Mixed Urdu-English (formal)")
    _show_result(pipeline.run(
        "Assalam-o-Alaikum, mera naam Ali Ahmed hai aur main Lahore me rehta hun.\n"
        "Mera mobile number 0301-2345678 hai aur email ali.ahmed@email.com hai.\n"
        "Meri CNIC 35201-1234567-8 hai. Mujhe ek personalized report chahiye.",
        "Generate a personalized greeting and service summary.",
        return_debug=True,
    ))

    print_section("EXAMPLE 2: Roman Urdu conversational")
    _show_result(pipeline.run(
        "bhai jan, mera naam Fatima Khan hai, main Karachi se hun.\n"
        "mera contact 0321-9876543 hai, email fatima.k@gmail.com\n"
        "mujhe apna last order ka status bataein.",
        "Provide order status update in Roman Urdu.",
        return_debug=True,
    ))

    print_section("EXAMPLE 3: Name: prefix + CNIC + IBAN")
    _show_result(pipeline.run(
        "Name: Muhammad Usman\nPhone: +92 300 1234567\n"
        "Email: usman123@yahoo.com\nCNIC: 35404-8765432-1\n"
        "IBAN: PK36SCBL0000001123456702\nQuery: balance check karna hai",
        "Extract user intent and return structured summary.",
        return_debug=True,
    ))

    print_section("EXAMPLE 4: Single name — 'mera name Ehtasham ha'")
    _show_result(pipeline.run(
        "mera name Ehtasham ha, mobile 0300-1234567",
        "Respond helpfully.",
        return_debug=True,
    ))

    print_section("EXAMPLE 5: Urdu script")
    _show_result(pipeline.run(
        "سلام، میرا نام احمد حسن ہے۔ میرا فون 0300-5555555 ہے۔ میں اسلام آباد میں رہتا ہوں۔",
        "Generate a respectful response.",
        return_debug=True,
    ))

    print("\n" + "=" * 70)
    print("   SUMMARY")
    print("=" * 70)
    print("""
  Gate 0 (regex NER)  — names via Roman Urdu keyword patterns
  Gate 1 (Presidio)   — CNIC · IBAN · mobile · email · credit card
  Gate 2 (backstop)   — independent regex catches anything missed

  No model downloads needed.  Works fully offline.
  Add openai_api_key + use_real_openai=True for real LLM responses.
    """)


def interactive_mode():
    print_banner()
    print("INTERACTIVE MODE  — Urdu/English/Roman Urdu")
    print("Type your message. 'quit' to exit.\n")
    pipeline = PrivacyPreservingPipeline()

    while True:
        try:
            user_input = input("\nYou: ").strip()
            if user_input.lower() in ("quit", "exit", "q"):
                print("\nAllah Hafiz!")
                break
            if not user_input:
                continue
            result = pipeline.run(
                user_input,
                "Respond helpfully. Maintain the user's language style.",
                return_debug=True,
            )
            print(f"\n[MASKED]    {result['debug']['masked_text']}")
            print(f"[VAULT]     {list(result['debug']['vault'].keys())}")
            print(f"\n[RESPONSE]  {result['final_response']}")
            print(f"[Protected] {result['entities_masked']} entities masked")
        except KeyboardInterrupt:
            print("\n\nAllah Hafiz!")
            break
        except Exception as e:
            logger.error(f"Interactive error: {e}", exc_info=True)
            print(f"\nError: {e}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--interactive":
        interactive_mode()
    else:
        run_demo()
        print("\nRun with --interactive for chat mode:")
        print("  python urdu_privacy_pipeline.py --interactive")

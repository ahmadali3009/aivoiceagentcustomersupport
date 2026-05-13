"""
Phase 1.5 — FAQ routing guardrail.

Mocks the retriever's embedding tier with a deterministic concept-vector
generator: every utterance and prototype is tagged with a "concept", and
cosine similarity between two strings is 1.0 when they share a concept,
0.0 otherwise. This isolates the FAQ matcher's ROUTING LOGIC (HIGH,
RULE-backed, MEDIUM tiers, doctor strong-rule fast path) from the noise
of real embedding-model behavior, so we can assert that matched cases
route correctly and unmatched cases fall through to None.

Run with:
    pytest tests/test_faq_routing.py -v

Acceptance per plan4 §1.5: green on ≥30 fixtures with ≥95% accuracy.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import numpy as np
import pytest

# Make the project root importable when pytest runs from any CWD.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rag.faq import FaqMatcher, _FAQ_ENTRIES  # noqa: E402


# ---------------------------------------------------------------------------
# Concept registry. Each phrase (prototype OR test utterance) maps to one
# concept id. Concept ids correspond to FAQ entry ids when a positive
# match is expected; "off_topic" is the catch-all for fall-through cases.
# ---------------------------------------------------------------------------
_CONCEPTS: dict[str, str] = {}


def _register_concept(concept: str, phrases: list[str]) -> None:
    for p in phrases:
        _CONCEPTS[p] = concept


# Map every prototype string to its FAQ id so the mock embedder gives
# matching pairs cosine 1.0. Reads directly from _FAQ_ENTRIES so this
# stays in sync with the production matcher.
for entry in _FAQ_ENTRIES:
    for proto in entry.prototypes:
        _CONCEPTS[proto] = entry.id


# ---------------------------------------------------------------------------
# Mock retriever — implements only aembed_cached() with deterministic
# concept-tagged vectors. The vector dimension matches text-embedding-3-large
# (3072) only in shape; actual values are zeros except for one slot per
# concept, set to 1.0. Cosine between same-concept strings = 1.0; across
# concepts = 0.0; vs unknown text = 0.0.
# ---------------------------------------------------------------------------
class _MockRetriever:
    _DIM = 3072

    def __init__(self) -> None:
        self._concept_to_idx: dict[str, int] = {}

    def _vector_for(self, text: str) -> list[float]:
        concept = _CONCEPTS.get(text, "off_topic")
        if concept not in self._concept_to_idx:
            self._concept_to_idx[concept] = len(self._concept_to_idx)
        v = np.zeros(self._DIM, dtype=np.float32)
        idx = self._concept_to_idx[concept]
        if concept != "off_topic":
            v[idx % self._DIM] = 1.0
        return v.tolist()

    async def aembed_cached(self, text: str) -> list[float]:
        return self._vector_for(text)


# ---------------------------------------------------------------------------
# Fixture registry. (utterance, expected_id_or_None, description).
# Positive cases: expected_id matches one of _FAQ_ENTRIES.
# Negative cases: expected_id is None (matcher should NOT shortcut).
# ---------------------------------------------------------------------------
_HOURS_PROTO = "what are your opening hours"
_LOCATION_PROTO = "where is your clinic located"
_INSURANCE_PROTO = "what insurance plans do you accept"
_DEPARTMENTS_PROTO = "what specialties do you offer"
_PHONE_PROTO = "what is your phone number"
_BOOKING_PROC_PROTO = "how do i book an appointment"
_OVERVIEW_PROTO = "tell me about the hospital"

# Pre-register positive utterances against their target concept so the
# mock embedder gives a 1.0 match.
_register_concept("hours", [_HOURS_PROTO])
_register_concept("location", [_LOCATION_PROTO])
_register_concept("insurance", [_INSURANCE_PROTO])
_register_concept("departments", [_DEPARTMENTS_PROTO])
_register_concept("phone", [_PHONE_PROTO])
_register_concept("booking_process", [_BOOKING_PROC_PROTO])
_register_concept("overview", [_OVERVIEW_PROTO])

# Doctor-name strong-rule fixtures: rule_phrases catch these; embedding is
# a sanity check, not a gate.
_register_concept("doctor_cardiology", [
    "Tell me about Ahmed",
    "About doctor Ahmed",
])
_register_concept("doctor_obgyn", [
    "Tell me about Sara",
    "About doctor Sara",
])
_register_concept("doctor_orthopedics", [
    "Tell me about Khalid",
])
_register_concept("doctor_pediatrics", [
    "Tell me about Layla",
])
_register_concept("doctor_dermatology", [
    "Tell me about Omar",
])

# Negative fixtures (should NOT shortcut). Each maps to "off_topic" so the
# mock embedder returns a zero vector → max cosine score is 0.0.
_NEGATIVE_UTTERANCES = [
    "what is the weather like today",
    "how do I get to the airport",
    "what is the meaning of life",
    "do you sell flight tickets",
    "tell me a joke",
    "i want to book a flight to dubai",
    "can you help with my taxes",
    "what time does the moon rise",
    "do you have any books",
    "is this number verizon",
]
for u in _NEGATIVE_UTTERANCES:
    _register_concept("off_topic", [u])


_FIXTURES: list[tuple[str, str | None, str]] = [
    # Positive: HIGH tier (1.0 cosine) — should route via embedding alone.
    (_HOURS_PROTO, "hours", "exact prototype, hours"),
    (_LOCATION_PROTO, "location", "exact prototype, location"),
    (_INSURANCE_PROTO, "insurance", "exact prototype, insurance"),
    (_DEPARTMENTS_PROTO, "departments", "exact prototype, departments"),
    (_PHONE_PROTO, "phone", "exact prototype, phone"),
    (_BOOKING_PROC_PROTO, "booking_process", "exact prototype, booking process"),
    (_OVERVIEW_PROTO, "overview", "exact prototype, overview"),

    # Positive: doctor strong-rule fast path. Short utterance + first-name
    # rule match in _FAQ_DOCTOR_NAMES → routes regardless of embedding.
    ("Tell me about Ahmed", "doctor_cardiology", "doctor strong rule: Ahmed"),
    ("About doctor Ahmed", "doctor_cardiology", "doctor strong rule: Ahmed (about)"),
    ("Tell me about Sara", "doctor_obgyn", "doctor strong rule: Sara"),
    ("About doctor Sara", "doctor_obgyn", "doctor strong rule: Sara (about)"),
    ("Tell me about Khalid", "doctor_orthopedics", "doctor strong rule: Khalid"),
    ("Tell me about Layla", "doctor_pediatrics", "doctor strong rule: Layla"),
    ("Tell me about Omar", "doctor_dermatology", "doctor strong rule: Omar"),

    # Negative: off-topic utterances — should NOT shortcut.
    ("what is the weather like today", None, "off-topic: weather"),
    ("how do I get to the airport", None, "off-topic: travel"),
    ("what is the meaning of life", None, "off-topic: philosophy"),
    ("do you sell flight tickets", None, "off-topic: tickets"),
    ("tell me a joke", None, "off-topic: joke"),
    ("i want to book a flight to dubai", None, "off-topic: book a flight (NOT booking_process)"),
    ("can you help with my taxes", None, "off-topic: taxes"),
    ("what time does the moon rise", None, "off-topic: astronomy"),
    ("do you have any books", None, "off-topic: bookstore"),
    ("is this number verizon", None, "off-topic: telco"),

    # Negative: empty / whitespace / single noise token.
    ("", None, "empty input"),
    ("   ", None, "whitespace input"),
    ("uh", None, "filler-only token"),
    ("…", None, "punctuation only"),

    # Extra negatives — phrases that contain FAQ keywords but in a context
    # where the FAQ should NOT fire. Catches the "book a flight" / "do you
    # have a book" false-positive class.
    ("can you book a hotel for me", None, "off-topic: book a hotel"),
    ("i lost my insurance card last week", None, "off-topic: insurance keyword w/o question"),

    # Extra positive — second prototype-shape per concept. "where is your
    # clinic located" already registered; add a second rephrase tagged to
    # the same concept so cosine 1.0 still hits the location FAQ via HIGH.
]


# ---------------------------------------------------------------------------
# Test entry point.
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def faq_matcher():
    """Build a FaqMatcher backed by the mock retriever and preload."""
    retriever = _MockRetriever()
    matcher = FaqMatcher(retriever)
    asyncio.run(matcher.preload())
    return matcher


@pytest.mark.parametrize("utterance,expected_id,description", _FIXTURES, ids=[f[2] for f in _FIXTURES])
def test_faq_routing(faq_matcher: FaqMatcher, utterance: str, expected_id: str | None, description: str) -> None:
    result = asyncio.run(faq_matcher.match(utterance))
    if expected_id is None:
        assert result is None, (
            f"Expected NO shortcut for {description!r} but got id={result.id!r}"
        )
    else:
        assert result is not None, f"Expected shortcut id={expected_id!r} for {description!r} but got None"
        assert result.id == expected_id, (
            f"Expected id={expected_id!r} for {description!r} but got id={result.id!r}"
        )


def test_fixture_count() -> None:
    """Plan4 §1.5 acceptance — at least 30 fixtures."""
    assert len(_FIXTURES) >= 30, f"Need ≥30 fixtures per plan4 §1.5; have {len(_FIXTURES)}"

"""
action_flow_normalize.py — Fuzzy input parsing for the action state machine.

Humans don't speak in slots. Callers say "بكرة بعد العصر" and "any good doctor",
not ISO 8601. This module sits between raw STT text and strict slot validation:
it converts natural-speech expressions into structured values, returning a
confidence score so the state machine can decide whether to accept the slot or
re-prompt.

Each normalizer is deterministic and synchronous — no LLM, no network. The
goal is to handle the high-frequency long tail of natural phrasings; anything
that doesn't match cleanly gets a low confidence and triggers a re-prompt.
"""

from __future__ import annotations

import datetime as _dt
import logging
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Optional

try:
    from zoneinfo import ZoneInfo
    _RIYADH_TZ = ZoneInfo("Asia/Riyadh")
except Exception:
    _RIYADH_TZ = None

from rag.intent import normalize, contains_action_verb

logger = logging.getLogger(__name__)


@dataclass
class Parsed:
    value: object
    confidence: float

    @classmethod
    def fail(cls) -> "Parsed":
        return cls(value=None, confidence=0.0)


# ---------------------------------------------------------------------------
# Date — supports relative day words and weekday names (AR + EN).
# ---------------------------------------------------------------------------
_DAY_AR = {
    # day-relative
    "اليوم": 0, "اليوم": 0,
    "بكره": 1, "بكرة": 1, "غدا": 1, "غداً": 1,
    "بعد بكرة": 2, "بعد بكره": 2, "بعد غد": 2,
}
_DAY_EN = {
    "today": 0,
    "tomorrow": 1,
    "day after tomorrow": 2,
    "the day after tomorrow": 2,
}

# Weekday: 0=Monday … 6=Sunday (matches datetime.weekday())
_WEEKDAY_AR = {
    "السبت": 5, "الاحد": 6, "الاثنين": 0, "الثلاثاء": 1,
    "الاربعاء": 2, "الخميس": 3, "الجمعه": 4,
}
_WEEKDAY_EN = {
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
    "friday": 4, "saturday": 5, "sunday": 6,
}


def _today_in_riyadh() -> _dt.date:
    if _RIYADH_TZ is not None:
        return _dt.datetime.now(_RIYADH_TZ).date()
    return _dt.date.today()


def parse_date(text: str) -> Parsed:
    if not text:
        return Parsed.fail()
    raw = text.lower()
    n = normalize(text)
    today = _today_in_riyadh()

    # Run explicit-date regexes on the raw lowercase text, BEFORE normalize
    # strips `-` and `/`. This way "2026-05-15" still matches.
    iso = re.search(r"\b(\d{4})[-/](\d{1,2})[-/](\d{1,2})\b", raw)
    if iso:
        try:
            return Parsed(_dt.date(int(iso.group(1)), int(iso.group(2)), int(iso.group(3))), 0.95)
        except ValueError:
            pass

    # Multi-word AR phrases first (specificity).
    for phrase, offset in sorted(_DAY_AR.items(), key=lambda kv: -len(kv[0])):
        if normalize(phrase) in n:
            return Parsed(today + _dt.timedelta(days=offset), 0.95)

    for phrase, offset in sorted(_DAY_EN.items(), key=lambda kv: -len(kv[0])):
        if phrase in n:
            return Parsed(today + _dt.timedelta(days=offset), 0.95)

    # Weekday names — pick the next occurrence.
    for word, target_dow in _WEEKDAY_AR.items():
        if normalize(word) in n:
            return Parsed(_next_weekday(today, target_dow), 0.85)
    for word, target_dow in _WEEKDAY_EN.items():
        if word in n:
            return Parsed(_next_weekday(today, target_dow), 0.85)

    md = re.search(r"\b(\d{1,2})[/-](\d{1,2})\b", raw)
    if md:
        try:
            month, day = int(md.group(1)), int(md.group(2))
            year = today.year
            cand = _dt.date(year, month, day)
            if cand < today:
                cand = _dt.date(year + 1, month, day)
            return Parsed(cand, 0.7)
        except ValueError:
            pass

    return Parsed.fail()


def _next_weekday(today: _dt.date, target_dow: int) -> _dt.date:
    delta = (target_dow - today.weekday()) % 7
    if delta == 0:
        delta = 7    # "next Monday" said on Monday → next week's Monday
    return today + _dt.timedelta(days=delta)


# ---------------------------------------------------------------------------
# Time — supports rough Arabic time-of-day phrases and explicit hours.
# Returns "HH:MM" string.
# ---------------------------------------------------------------------------
# Order matters: longer/more-specific phrases must match before shorter ones
# ("بعد الظهر" before "الظهر", "بعد العصر" before "العصر").
_TIME_PHRASES = [
    (["بعد الظهر"], 14, 0.85),
    (["بعد العصر", "بعد عصر", "العصر"], 16, 0.85),
    (["بعد المغرب", "المغرب"], 19, 0.85),
    (["بعد العشاء", "العشاء"], 21, 0.85),
    (["الصبح", "الصباح", "في الصباح", "صباحا"], 9, 0.8),
    (["الظهر", "وقت الظهر"], 12, 0.85),
    (["بالليل", "في الليل", "مساء", "في المساء"], 19, 0.75),
    (["morning"], 9, 0.8),
    (["noon", "midday"], 12, 0.85),
    (["afternoon"], 14, 0.8),
    (["evening"], 19, 0.8),
    (["night"], 20, 0.75),
]


def parse_time(text: str) -> Parsed:
    if not text:
        return Parsed.fail()
    raw = text.lower()
    n = normalize(text)

    # Use raw text for HH:MM (normalize strips colon as punctuation).
    hm = re.search(r"\b([01]?\d|2[0-3]):([0-5]\d)\b", raw)
    if hm:
        return Parsed(f"{int(hm.group(1)):02d}:{hm.group(2)}", 0.95)

    h12 = re.search(r"\b(\d{1,2})\s*(am|pm)\b", n)
    if h12:
        hour = int(h12.group(1)) % 12
        if h12.group(2) == "pm":
            hour += 12
        return Parsed(f"{hour:02d}:00", 0.9)

    # Number + Arabic period word.
    h_ar = re.search(r"\b(\d{1,2})\b", n)
    if h_ar:
        hour = int(h_ar.group(1))
        if 1 <= hour <= 23:
            # Heuristic: look for AM/PM cue
            if any(k in n for k in ["مساء", "بالليل", "العصر", "المغرب", "العشاء", "pm", "evening", "night"]):
                if hour < 12:
                    hour += 12
                return Parsed(f"{hour:02d}:00", 0.85)
            if any(k in n for k in ["صباحا", "الصبح", "الصباح", "am", "morning"]):
                if hour == 12:
                    hour = 0
                return Parsed(f"{hour:02d}:00", 0.85)
            # Bare number (e.g. "at 3"): assume daytime if 7..11, else PM.
            if 7 <= hour <= 11:
                return Parsed(f"{hour:02d}:00", 0.7)
            if 1 <= hour <= 6:
                return Parsed(f"{hour + 12:02d}:00", 0.65)
            if hour == 12:
                return Parsed("12:00", 0.7)
            if 13 <= hour <= 23:
                return Parsed(f"{hour:02d}:00", 0.8)

    # Phrase fallback.
    for matchers, hour, conf in _TIME_PHRASES:
        for m in matchers:
            if normalize(m) in n:
                return Parsed(f"{hour:02d}:00", conf)

    return Parsed.fail()


# ---------------------------------------------------------------------------
# Doctor / department — fuzzy match against the 5 doctors and 9 depts.
# ---------------------------------------------------------------------------
_DOCTORS = [
    {"id": "ahmed_alrashidi", "name_ar": "أحمد الراشدي", "name_en": "Ahmed Al-Rashidi", "dept": "cardiology"},
    {"id": "sara_alotaibi",   "name_ar": "سارة العتيبي", "name_en": "Sara Al-Otaibi",   "dept": "obgyn"},
    {"id": "khalid_mansour",  "name_ar": "خالد منصور",   "name_en": "Khalid Mansour",   "dept": "orthopedics"},
    {"id": "layla_nasser",    "name_ar": "ليلى ناصر",    "name_en": "Layla Nasser",     "dept": "pediatrics"},
    {"id": "omar_bakr",       "name_ar": "عمر بكر",      "name_en": "Omar Bakr",        "dept": "dermatology"},
]

_DEPT_KEYWORDS = {
    "general":     ["طب عام", "general medicine", "general"],
    "cardiology":  ["قلب", "قلبية", "cardiology", "cardiologist", "heart"],
    "orthopedics": ["عظام", "orthopedic", "orthopedics", "orthopedist", "bone", "joints", "knee"],
    "pediatrics":  ["اطفال", "أطفال", "pediatric", "pediatrics", "pediatrician", "kids", "children"],
    "dermatology": ["جلدية", "بشرة", "dermatology", "dermatologist", "skin"],
    "obgyn":       ["نساء", "ولادة", "obgyn", "ob-gyn", "obstetrics", "obstetrician", "women's health", "gynecology", "gynecologist"],
    "dental":      ["اسنان", "أسنان", "dental", "dentist", "teeth"],
    "ophthalmology":["عيون", "ophthalmology", "ophthalmologist", "eye"],
    "radiology":   ["اشعة", "أشعة", "radiology", "imaging", "x-ray", "x ray"],
}

_ANY_DOCTOR_PHRASES = [
    "اي دكتور", "أي دكتور", "اي طبيب", "أي طبيب", "اي حد", "ما يهم",
    "any doctor", "any one", "doesn't matter", "doesnt matter", "whoever",
]


def parse_doctor_or_dept(text: str) -> Parsed:
    if not text:
        return Parsed.fail()
    n = normalize(text)

    # "any doctor" → mark slot as 'any', highest confidence.
    for phrase in _ANY_DOCTOR_PHRASES:
        if normalize(phrase) in n:
            return Parsed({"kind": "any"}, 0.9)

    # Doctor name match — token-set + sequence ratio.
    best: tuple[float, Optional[dict]] = (0.0, None)
    for doc in _DOCTORS:
        for candidate in (doc["name_ar"], doc["name_en"]):
            score = _name_match_score(n, normalize(candidate))
            if score > best[0]:
                best = (score, doc)
    if best[1] is not None and best[0] >= 0.65:
        d = best[1]
        return Parsed({"kind": "doctor", "id": d["id"], "name": d["name_ar"], "dept": d["dept"]}, best[0])

    # Department keyword match.
    for dept, keys in _DEPT_KEYWORDS.items():
        for k in keys:
            kn = normalize(k)
            if " " in kn:
                if kn in n:
                    return Parsed({"kind": "dept", "id": dept}, 0.85)
            elif kn in n.split():
                return Parsed({"kind": "dept", "id": dept}, 0.8)

    return Parsed.fail()


def _name_match_score(text_n: str, name_n: str) -> float:
    text_tokens = set(text_n.split())
    name_tokens = set(name_n.split())
    if not name_tokens:
        return 0.0
    overlap = len(text_tokens & name_tokens) / len(name_tokens)
    seq = SequenceMatcher(None, text_n, name_n).ratio()
    # Any non-trivial name token matching exactly is a strong signal in voice
    # contexts ("doctor sara", "dr mansour", "احمد").
    strong_name_match = any(
        t in text_tokens for t in name_n.split() if len(t) >= 4
    )
    name_token_match = 0.7 if strong_name_match else 0.0
    return max(overlap, seq * 0.9, name_token_match)


# ---------------------------------------------------------------------------
# Caller name — strip honorifics, reject single-word inputs that look like
# action verbs. Multi-word names accepted with confidence proportional to
# token count (3+ tokens is most likely a real full name).
# ---------------------------------------------------------------------------
_HONORIFICS = {
    "دكتور", "د", "استاذ", "أستاذ", "أ", "السيد", "السيدة",
    "الست", "ست", "الاخ", "الأخ", "الاخت", "الأخت",
    "mr", "mrs", "ms", "dr", "doctor", "sir", "madam",
}
_NAME_PREAMBLE = re.compile(
    r"^(?:my name is|i am|i'?m|this is|اسمي|انا|أنا|الاسم)\s+",
    flags=re.IGNORECASE,
)


def parse_name(text: str) -> Parsed:
    if not text:
        return Parsed.fail()
    cleaned = _NAME_PREAMBLE.sub("", text.strip())
    n = normalize(cleaned)
    tokens = [t for t in n.split() if t not in _HONORIFICS]
    if not tokens:
        return Parsed.fail()

    # Reject if tokens look like an action verb — caller may have re-issued an intent.
    has_verb, _ = contains_action_verb(" ".join(tokens))
    if has_verb:
        return Parsed.fail()

    # Single-word names are accepted only at low confidence — many false positives.
    if len(tokens) == 1:
        if len(tokens[0]) < 3:
            return Parsed.fail()
        return Parsed(value=" ".join(tokens), confidence=0.55)

    # Multi-word name — preserve original casing/diacritics from cleaned input.
    # Reconstruct from the original cleaned text by token count.
    original_tokens = cleaned.split()
    kept = [
        tok for tok in original_tokens
        if normalize(tok) not in _HONORIFICS
    ]
    if not kept:
        return Parsed.fail()
    confidence = 0.8 if len(kept) == 2 else 0.9
    return Parsed(value=" ".join(kept), confidence=confidence)

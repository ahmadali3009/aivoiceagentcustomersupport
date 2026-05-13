"""
keyterms.py — STT vocabulary shaping for the BioHealth voice agent.

Two layers, each independently gated by an env flag:

  Layer A  (STT_KEYTERM_EXTEND=1)
    build_keyterms() returns the expanded Deepgram keyterm list.
    Covers doctor first + last names in EN and AR script, clinic action
    terms in both languages. Passed to Deepgram at session init — influences
    what Deepgram emits, not what we do with it afterward.

  Layer B  (STT_NORMALIZE_ALIASES=1, STT_NORMALIZE_CORRECTIONS=1)
    normalize() runs ONE pass over the final transcript text.
    Entries are tagged by kind so each layer's contribution is logged
    and measured independently.

    - kind="alias"      AR-script → EN-canonical cross-script unification
                        (e.g. "أحمد" → "Ahmed").  Gate: STT_NORMALIZE_ALIASES
    - kind="correction" Known Deepgram mistranscriptions → correct form
                        (e.g. "Bio Health" → "BioHealth").
                        Gate: STT_NORMALIZE_CORRECTIONS

Both layers are additive; with all flags off this module is a no-op and
agent.py behaviour is byte-identical to before.
"""

import json
import logging
import os
import time
from pathlib import Path

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Layer A — Deepgram keyterm list
# ---------------------------------------------------------------------------

# Doctors extracted from rag/faq.py entries (single source of truth).
# Format: (first_en, last_en, last_en_alt, first_ar, last_ar, specialty_en, specialty_ar)
_DOCTORS = [
    ("Ahmed",  "Al-Rashidi", "Rashidi",  "أحمد", "الراشدي", "cardiologist",  "قلب"),
    ("Layla",  "Nasser",     "Nasser",   "ليلى", "ناصر",    "pediatrician",  "أطفال"),
    ("Omar",   "Bakr",       "Bakr",     "عمر",  "بكر",     "dermatologist", "جلدية"),
    ("Khalid", "Mansour",    "Mansour",  "خالد", "منصور",   "orthopedic",    "عظام"),
    ("Sara",   "Al-Otaibi",  "Otaibi",   "سارة", "العتيبي", "obstetrician",  "نساء"),
]

# Clinic/action vocabulary always boosted (EN and AR).
_CLINIC_TERMS_EN = [
    "appointment:3", "make an appointment:3", "book an appointment:3",
    "booking:2", "cancel:2", "reschedule:2", "transfer:2",
    "insurance:2", "location",
    "BioHealth:3",
    "Bupa Arabia:4", "Tawuniya:4", "MedGulf:4",
    "Dallah Hospital:3", "Habib:3",
    "Riyadh:2",
    "cardiologist:2", "pediatrician:2", "dermatologist:2", "orthopedic:2",
    # Generic business-hours vocabulary — added 2026-05-11 after a caller
    # asking about "hospital timing" was mistranscribed as
    # "what's current I think." "hospital" was previously only boosted as
    # part of brand names (Dallah Hospital, Habib); "timing" / "schedule"
    # were absent entirely.
    "hospital:3", "timing:2", "schedule:2", "open:2",
    "hours:2", "doctor:2",
]

_CLINIC_TERMS_AR = [
    "موعد:3", "حجز:2", "إلغاء:2", "تحويل:2",
    "بوبا:4", "التعاونية:4", "ميدغلف:4",
]


def build_keyterms(language: str = "en") -> list[str]:
    """
    Return the expanded Deepgram keyterm list for the given call language.
    Always returns both EN and AR terms — Deepgram nova-3 multilingual
    handles them in parallel.

    Falls back to the original hardcoded list when STT_KEYTERM_EXTEND != '1'.
    """
    if os.getenv("STT_KEYTERM_EXTEND", "0") != "1":
        # Default keyterm list — also boosts generic business-hours
        # vocabulary (added 2026-05-11). See _CLINIC_TERMS_EN above for
        # the rationale on hospital/timing/schedule/open additions.
        return [
            "hours:2", "doctor:2",
            "appointment:3", "make an appointment:3", "book an appointment:3",
            "insurance:2", "location",
            "BioHealth:3",
            "Bupa Arabia:4", "Tawuniya:4", "MedGulf:4",
            "Dallah Hospital:3", "Habib:3",
            "Riyadh:2",
            "cardiologist:2", "pediatrician:2", "dermatologist:2", "orthopedic:2",
            "hospital:3", "timing:2", "schedule:2", "open:2",
            # Interrogative function words — added 2026-05-12 after Deepgram
            # systematically mistranscribed "What" as "And we" / "And here"
            # for an accented-English caller. Light boost (:1) on bare
            # short words — heavy boost would over-fire on legit speech.
            # Compound forms carry the heavier (:2) weight because they
            # require a bigram match (safer).
            "what:1", "about:1", "what are:2", "what about:2", "tell me:2",
            "Sara", "Ahmed", "Khalid", "Layla", "Omar",
        ]

    terms: list[str] = list(_CLINIC_TERMS_EN) + list(_CLINIC_TERMS_AR)

    for first_en, last_en, last_alt, first_ar, last_ar, specialty_en, specialty_ar in _DOCTORS:
        # EN first name (already in original list but keep here for clarity)
        terms.append(f"{first_en}:3")
        # EN last name — both hyphenated and unhyphenated (Deepgram tokenizer
        # splits hyphens unreliably so we boost both forms)
        terms.append(f"{last_en}:3")
        if last_alt != last_en:
            terms.append(f"{last_alt}:3")
        # AR first name
        terms.append(f"{first_ar}:3")
        # AR last name
        terms.append(f"{last_ar}:3")
        # Specialty (EN; AR specialty terms already in _CLINIC_TERMS_AR or doctor's last-name slot)
        terms.append(f"{specialty_en}:2")
        terms.append(f"{specialty_ar}:2")

    logger.debug("STT_KEYTERM_EXTEND: %d keyterms built for language=%s", len(terms), language)
    return terms


# ---------------------------------------------------------------------------
# Layer B — post-STT normalization (single pass, tagged entries)
# ---------------------------------------------------------------------------

# Each entry: (pattern, replacement, kind)
# kind="alias"      → cross-script name unification (AR script → EN canonical)
# kind="correction" → known Deepgram mistranscription → correct form
#
# Rollout:
#   - Aliases ship first (STT_NORMALIZE_ALIASES=1), corrections ship second
#     (STT_NORMALIZE_CORRECTIONS=1) so each layer's WER contribution is
#     measurable against the prior baseline.
#
# Rules:
#   - Literal string replacement only — no regex, no fuzzy, no ML.
#   - Aliases and corrections operate on disjoint surface forms: aliases are
#     AR-script → EN, corrections are EN-script → EN. No double-correction risk.
#   - Cap at ~30 entries total; grow from observed call-log errors only.
_NORMALIZATION_ENTRIES: list[tuple[str, str, str]] = [
    # -------------------------------------------------------------------------
    # Aliases — AR script → EN canonical
    # -------------------------------------------------------------------------
    ("أحمد",    "Ahmed",       "alias"),
    ("سارة",    "Sara",        "alias"),
    ("سارا",    "Sara",        "alias"),
    ("خالد",    "Khalid",      "alias"),
    ("ليلى",    "Layla",       "alias"),
    ("عمر",     "Omar",        "alias"),
    # Last names
    ("الراشدي", "Al-Rashidi",  "alias"),
    ("ناصر",    "Nasser",      "alias"),
    ("بكر",     "Bakr",        "alias"),
    ("منصور",   "Mansour",     "alias"),
    ("العتيبي", "Al-Otaibi",   "alias"),
    # Clinic/insurance brands
    ("توانية",  "Tawuniya",    "alias"),
    ("التعاونية", "Tawuniya",  "alias"),
    ("ميدغلف",  "MedGulf",     "alias"),
    ("بوبا",    "Bupa",        "alias"),
    # -------------------------------------------------------------------------
    # Corrections — known Deepgram EN-script mistranscriptions
    # Seeded from real call-log errors; grow cautiously (cap ~15 correction entries).
    # -------------------------------------------------------------------------
    ("Bio Health",  "BioHealth",  "correction"),
    ("Biohealth",   "BioHealth",  "correction"),
    ("Al Otaibi",   "Al-Otaibi",  "correction"),
    ("Aloutaibi",   "Al-Otaibi",  "correction"),
    ("Al-Otaiby",   "Al-Otaibi",  "correction"),
    ("Al Rashidi",  "Al-Rashidi", "correction"),
    ("the Tawuni",  "Tawuniya",   "correction"),
    ("to a knee",   "Tawuniya",   "correction"),
    ("MedGolf",     "MedGulf",    "correction"),
    ("Med Gulf",    "MedGulf",    "correction"),
    # -------------------------------------------------------------------------
    # Deepgram repetition artifacts on accented-English audio (2026-05-12).
    # The DOUBLED-WORD pattern ("we we got we got") is a Deepgram echo-handling
    # artifact and never appears in natural English — safe to correct. The
    # shorter "And we we got" still has the doubled "we we" tell. Verified
    # against a real session where Deepgram heard "What about the logistic
    # part?" as "And we we got we got logistic part."
    #
    # Longer pattern first — Layer B does one pass in declaration order, so
    # the longer string matches before the shorter prefix replaces a subset.
    # -------------------------------------------------------------------------
    ("we we got we got", "what about",  "correction"),
    ("And we we got",    "What about",  "correction"),
    # -------------------------------------------------------------------------
    # Doctor-name phonetic confusion (2026-05-13). Deepgram has been heard
    # mistranscribing "doctor Layla" as "doctor Pavila" / "Pavila" on
    # accented-English audio (the soft "L-" onset gets re-attacked as "P-"
    # after the BVC suppression of the leading transient). Symptom-patch
    # only — root cause is the onset-clipping addressed by Stage 2a/2b.
    # "Pavila" is not a real word or clinic-context name, so the bare
    # form is safe to globally rewrite. Longer pattern listed first so the
    # single-pass replacement catches "doctor Pavila" before the bare
    # "Pavila" rule fires.
    # -------------------------------------------------------------------------
    ("doctor Pavila", "doctor Layla", "correction"),
    ("Doctor Pavila", "Doctor Layla", "correction"),
    ("Pavila",        "Layla",        "correction"),
]


def normalize(
    text: str,
    *,
    call_id: str = "",
    metrics_dir: str | None = None,
) -> str:
    """
    Run one pass over *text* applying enabled normalization entries.

    Flags:
        STT_NORMALIZE_ALIASES=1      enable alias entries
        STT_NORMALIZE_CORRECTIONS=1  enable correction entries

    Substitutions are logged per call to metrics/stt_norm_<call_id>.json when
    metrics_dir is provided. Each log entry includes the kind tag so layer-level
    attribution is preserved for analysis.

    Returns the normalized text (or the original if no flags are set).
    """
    enable_aliases     = os.getenv("STT_NORMALIZE_ALIASES",     "0") == "1"
    enable_corrections = os.getenv("STT_NORMALIZE_CORRECTIONS", "0") == "1"

    if not enable_aliases and not enable_corrections:
        return text

    result = text
    fired: list[dict] = []

    for pattern, replacement, kind in _NORMALIZATION_ENTRIES:
        if kind == "alias" and not enable_aliases:
            continue
        if kind == "correction" and not enable_corrections:
            continue
        if pattern in result:
            result = result.replace(pattern, replacement)
            fired.append({"pattern": pattern, "replacement": replacement, "kind": kind})
            logger.debug(
                "STT norm [%s] %r → %r", kind, pattern, replacement
            )

    if fired and metrics_dir:
        _write_norm_metrics(call_id, fired, metrics_dir)

    return result


def _write_norm_metrics(call_id: str, fired: list[dict], metrics_dir: str) -> None:
    """Append one substitution record to metrics/stt_norm_<call_id>.json."""
    try:
        path = Path(metrics_dir) / f"stt_norm_{call_id or 'unknown'}.json"
        records: list = []
        if path.exists():
            try:
                records = json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                records = []
        records.append({"ts": time.time(), "substitutions": fired})
        path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError as exc:
        logger.warning("Could not write stt_norm metrics: %s", exc)

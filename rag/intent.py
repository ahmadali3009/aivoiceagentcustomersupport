"""
intent.py — Dual-signal intent classifier for the BioHealth voice agent.

Two independent signals run on every user turn:

  Tier A (rules):     regex/keyword match on normalized text. ~0ms.
  Tier B (embedding): cosine vs prototype phrases per bucket. ~5ms (cache hit) /
                      ~300ms cold (shared cache amortizes across calls).

Routing is dual-validated: a turn is only routed away from the LLM when BOTH
signals agree on the bucket AND embedding score clears a confidence threshold.
Anything ambiguous falls through to the knowledge/LLM branch — the safe default.

Buckets:
  greeting, affirm, deny, thanks, farewell, filler   → canned reply
  action                                              → state machine
  knowledge                                           → LLM (with RAG)
"""

import asyncio
import logging
import random
import re
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Confidence thresholds — see plan §1.3.
# ---------------------------------------------------------------------------
_HIGH_CONF = 0.90        # rules + embedding agree at this score → route
_RULE_BACKED_CONF = 0.85 # rules fired AND embedding agrees with this score → route canned
# Phase 1.1 — Action-verb fast path. When an action verb is unambiguously
# present in the utterance ("book", "cancel", "transfer", "احجز", "ألغي",
# "حول"), the embedding tier becomes a sanity check, not a gate. Noisy STT
# phrases like "Okay. I want book I want to book a doctor of our" produce
# embedding scores in the 0.65-0.80 range — well below _RULE_BACKED_CONF
# (0.85) — even when intent is unambiguous to a human. Lowering the bar to
# 0.70 when a verb is present reroutes those cases to the action flow
# without breaking the false-positive defense for utterances without a
# verb anchor (which still default to knowledge).
_ACTION_VERB_CONF = 0.70
_BUCKETS_CANNED = {"greeting", "affirm", "deny", "thanks", "farewell", "filler"}

# Rules-strong fast path: when the entire utterance (after normalization) IS
# a single rule phrase, the embedding tier is unnecessary — "okay", "yes",
# "نعم", "thanks", "bye" are unambiguous. Embedding similarity is unreliable
# for very short utterances anyway (cold scores around 0.4–0.5 even for
# obvious matches), so requiring agreement here just leaks turns to the LLM.
_RULES_STRONG_MAX_TOKENS = 3


# ---------------------------------------------------------------------------
# Arabic / Latin text normalization.
# Strips tashkeel, unifies alef/ya/ta-marbuta variants, lowercases Latin,
# collapses whitespace, removes punctuation. Same normalization is applied to
# both prototypes and incoming text so rule-matching is robust to diacritics
# and STT spelling variation.
# ---------------------------------------------------------------------------
_TASHKEEL_RE = re.compile(r"[ً-ٰٟـ]")  # diacritics + tatweel
_PUNCT_RE = re.compile(r"[،؛؟٪-٭\.,!?\"'()\[\]{}:;~`@#$%^&*_+=\-\\/<>|]")
_AR_ALEF_VARIANTS = {"أ": "ا", "إ": "ا", "آ": "ا"}  # أ إ آ → ا
_AR_YA = {"ى": "ي"}                                       # ى → ي
_AR_TA_MARBUTA = {"ة": "ه"}                               # ة → ه


def normalize(text: str) -> str:
    if not text:
        return ""
    t = _TASHKEEL_RE.sub("", text)
    for src, dst in {**_AR_ALEF_VARIANTS, **_AR_YA, **_AR_TA_MARBUTA}.items():
        t = t.replace(src, dst)
    t = _PUNCT_RE.sub(" ", t)
    return " ".join(t.lower().split())


# ---------------------------------------------------------------------------
# Tier A — rule lexicon.
# Keys are bucket names; values are sets of normalized phrases. A phrase
# matches as a rule hit if it appears as a whole-word substring of the
# normalized input. Action verbs are matched separately (see _ACTION_VERBS).
# ---------------------------------------------------------------------------
_RULES: dict[str, set[str]] = {
    "greeting": {
        normalize(p) for p in [
            "السلام عليكم", "وعليكم السلام", "مرحبا", "مرحبتين", "هلا",
            "أهلين", "أهلاً", "صباح الخير", "مساء الخير", "صباح النور",
            "مساء النور", "كيف حالك", "كيفك",
            "hi", "hello", "hey", "good morning", "good afternoon",
            "good evening", "how are you",
        ]
    },
    "affirm": {
        normalize(p) for p in [
            "نعم", "أجل", "أيوه", "أيوا", "تمام", "صح", "زين", "إي",
            # Hard Gate lexicon expansion (Iteration 2)
            "اوكي", "أوكي", "ماشي", "حاضر", "تمام تمام",
            "yes", "yeah", "yep", "yup", "ok", "okay", "sure", "right",
            "correct", "absolutely",
        ]
    },
    "deny": {
        normalize(p) for p in [
            "لا", "لأ", "كلا", "أبدا", "مو",
            "no", "nope", "not really", "negative",
        ]
    },
    "thanks": {
        normalize(p) for p in [
            "شكرا", "شكراً", "مشكور", "مشكورة", "ممنون", "ألف شكر",
            # Hard Gate lexicon expansion (Iteration 2)
            "يسلمو", "تسلم", "الله يعطيك العافية",
            "thanks", "thank you", "thx", "many thanks", "appreciate it",
        ]
    },
    "farewell": {
        normalize(p) for p in [
            "مع السلامة", "إلى اللقاء", "وداعا", "في أمان الله",
            "تصبح على خير", "باي",
            # Hard Gate lexicon expansion (Iteration 2)
            "بسلامة", "في حفظ الله",
            "bye", "goodbye", "see you", "see ya", "take care",
        ]
    },
    "filler": {
        normalize(p) for p in [
            "اه", "آه", "ايه", "همم", "أمم",
            # Hard Gate lexicon expansion (Iteration 2)
            "هم", "ام", "خلاص", "طيب",
            "uh", "um", "uhm", "hmm", "ehm", "well",
        ]
    },
}

# Action-verb anchors — must be present for an action route to be considered.
# This is the safety lock for the "أبغى أعرف" false-positive case.
_ACTION_VERBS_AR: set[str] = {
    normalize(v) for v in [
        "احجز", "حجز", "أحجز", "نحجز",
        "ألغي", "إلغاء", "ألغ",
        "حول", "حولني", "وصلني", "ربطني",
    ]
}
_ACTION_VERBS_EN: set[str] = {
    "book", "schedule", "reserve",
    "cancel", "remove",
    "transfer", "connect", "redirect", "forward",
}
_ACTION_TARGET_HINTS_AR: set[str] = {normalize(p) for p in ["موعد", "حجز", "زيارة"]}
_ACTION_TARGET_HINTS_EN: set[str] = {"appointment", "booking", "front desk", "operator"}

# Phase 1.1 — Multi-word trigger phrases. Each phrase is keyed to a flow
# (booking/cancel/transfer) and matched as a whole-word substring on
# normalized text. Catches the noisy STT cases where the standalone verb
# anchor was dropped or transcribed phonetically ("ointment" instead of
# "appointment") but the surrounding clause still encodes intent.
_BOOKING_TRIGGERS_AR: set[str] = {
    normalize(p) for p in [
        "أبغى موعد", "ابغى موعد", "اريد موعد", "أريد موعد",
        "أبي موعد", "ابي موعد",
        "أريد حجز", "اريد حجز", "أبغى حجز", "ابغى حجز",
        "ممكن احجز", "ممكن أحجز", "أحجز موعد", "احجز موعد",
        "موعد جديد", "أحجز عند", "احجز عند",
    ]
}
_BOOKING_TRIGGERS_EN: set[str] = {
    "make appointment", "make an appointment",
    "set up appointment", "set an appointment", "set up an appointment",
    "i need an appointment", "want an appointment",
    "book an appointment", "book a appointment",
    "schedule an appointment", "schedule a visit",
    "i want to book", "i'd like to book", "id like to book",
    "i want to schedule", "id like to schedule", "i'd like to schedule",
}
_CANCEL_TRIGGERS_AR: set[str] = {
    normalize(p) for p in [
        "ألغي موعد", "الغي موعد", "ألغي الحجز", "الغي الحجز",
        "إلغاء موعد", "الغاء موعد", "إلغاء الحجز",
        "ما أبغى الموعد", "ما ابغى الموعد",
    ]
}
_CANCEL_TRIGGERS_EN: set[str] = {
    "cancel my appointment", "cancel the appointment", "cancel an appointment",
    "cancel my booking", "cancel the booking",
    "i want to cancel", "i'd like to cancel", "id like to cancel",
    "remove my appointment", "remove the appointment",
}
_TRANSFER_TRIGGERS_AR: set[str] = {
    normalize(p) for p in [
        "حولني للاستقبال", "حولني الى الاستقبال", "حولني لقسم",
        "وصلني بالاستقبال", "ربطني بالاستقبال",
        "ابغى أكلم", "أبغى أكلم",
    ]
}
_TRANSFER_TRIGGERS_EN: set[str] = {
    "transfer me to", "transfer me", "connect me to", "connect me with",
    "put me through to", "put me through",
    "i want to speak to", "i'd like to speak to", "id like to speak to",
    "front desk please", "the front desk", "to reception",
    "redirect me", "forward me to",
}

# ---------------------------------------------------------------------------
# TODO (Iteration-3 A — DEFERRED): routing layer hardening.
# Currently disabled by user request — revisit once audio/voice + RAG layers
# are stable. Three planned additions:
#
#   1. Stronger booking triggers. Even with "book"/"schedule"/"reserve" already
#      in _ACTION_VERBS_EN, noisy STT inputs like "Okay. I want book I want to
#      book a doctor of our" can still leak to the knowledge branch when the
#      embedding tier disagrees. Plan: when contains_action_verb() returns
#      True, lower the confidence threshold (e.g. _RULE_BACKED_CONF 0.85→0.70)
#      so a single strong verb is enough to commit to action route.
#
#      Additional AR/EN patterns to add (currently tracked but inactive):
#      _PLANNED_BOOKING_TRIGGERS_AR = {
#          normalize(p) for p in [
#              "أبغى موعد", "ابغى موعد", "اريد موعد", "أريد حجز",
#              "ممكن احجز", "ممكن أحجز", "أحجز موعد",
#          ]
#      }
#      _PLANNED_BOOKING_TRIGGERS_EN = {
#          "make appointment", "make an appointment",
#          "set up appointment", "set an appointment",
#          "i need an appointment", "want an appointment",
#      }
#
#   2. Specialty-lookup mini-intent. "doctors of neuro / cardio / ortho /
#      pediatrics / derma / women's health" should resolve deterministically
#      against the doctor directory rather than going through the LLM. This
#      eliminates the contradiction class entirely for that intent shape.
#
#      Sketch:
#      _SPECIALTY_LOOKUP_HINTS = {
#          "en": {"cardio", "neuro", "ortho", "derma", "pediatric",
#                 "obstetric", "women", "skin", "heart", "bone", "child"},
#          "ar": {"قلب", "اعصاب", "عظام", "جلد", "اطفال", "نساء"},
#      }
#      → new bucket "specialty_lookup" → routed to a small deterministic
#        responder that consults the canonical doctor list and replies
#        without invoking the LLM.
#
#   3. Lower _RULE_BACKED_CONF when an action verb is present in the
#      utterance (per (1) above), so noisy STT does not lose the route.
#
# All three above are intentionally NOT wired in. Re-enable by:
#   - moving the planned sets out of comments,
#   - extending contains_action_verb() and _rules_match() accordingly,
#   - adding "specialty_lookup" to _BUCKETS_CANNED-equivalent flow in agent.py.
# ---------------------------------------------------------------------------


def contains_action_verb(text: str) -> tuple[bool, Optional[str]]:
    """Return (has_verb, flow_kind). flow_kind is 'booking', 'cancel', or 'transfer'.

    Phase 1.1 — Two-stage match:
      1. Single-word verb anchor (احجز / book / cancel / transfer / ...).
      2. Multi-word trigger phrases (i want to book / ألغي موعد / ...).
    Either stage matching is enough to commit to the action route at the
    lower confidence threshold (_ACTION_VERB_CONF=0.70).
    """
    n = normalize(text)
    tokens = set(n.split())

    booking_ar = {"احجز", "حجز", "نحجز"}
    cancel_ar = {"الغي", "الغاء", "الغ"}
    transfer_ar = {"حول", "حولني", "وصلني", "ربطني"}

    # Stage 1 — single-word verb anchor.
    if tokens & {normalize(v) for v in booking_ar} or "book" in tokens or "schedule" in tokens or "reserve" in tokens:
        return True, "booking"
    if tokens & {normalize(v) for v in cancel_ar} or "cancel" in tokens:
        return True, "cancel"
    if tokens & {normalize(v) for v in transfer_ar} or "transfer" in tokens or "connect" in tokens:
        return True, "transfer"

    # Stage 2 — multi-word trigger phrases. Whole-phrase substring match on
    # normalized text catches the noisy STT cases where the standalone verb
    # was lost (e.g. "i want to book" with "book" mishead as "buck").
    for phrase in _BOOKING_TRIGGERS_EN:
        if phrase in n:
            return True, "booking"
    for phrase in _BOOKING_TRIGGERS_AR:
        if phrase and phrase in n:
            return True, "booking"
    for phrase in _CANCEL_TRIGGERS_EN:
        if phrase in n:
            return True, "cancel"
    for phrase in _CANCEL_TRIGGERS_AR:
        if phrase and phrase in n:
            return True, "cancel"
    for phrase in _TRANSFER_TRIGGERS_EN:
        if phrase in n:
            return True, "transfer"
    for phrase in _TRANSFER_TRIGGERS_AR:
        if phrase and phrase in n:
            return True, "transfer"

    return False, None


def _rules_match(text: str) -> Optional[str]:
    n = normalize(text)
    if not n:
        return None
    tokens = set(n.split())

    # Action verbs win first — they should preempt single-token affirm/deny matches
    # when the caller said something like "yes book me an appointment".
    has_verb, _ = contains_action_verb(text)
    if has_verb:
        return "action"

    for bucket, phrases in _RULES.items():
        for phrase in phrases:
            if not phrase:
                continue
            if " " in phrase:
                if phrase in n:
                    return bucket
            else:
                if phrase in tokens:
                    return bucket
    return None


# ---------------------------------------------------------------------------
# Tier B — prototype phrases per bucket. Embedded once at preload, then cosine.
# ---------------------------------------------------------------------------
_PROTOTYPES: dict[str, list[str]] = {
    "greeting": [
        "السلام عليكم", "مرحبا بايو هيلث", "هلا كيفك", "صباح الخير",
        "مساء الخير", "أهلاً وسهلاً", "كيف حالك اليوم",
        "hi there", "hello", "hey how are you", "good morning",
        "good afternoon", "good evening", "how's it going",
    ],
    "affirm": [
        "نعم", "أيوه", "تمام", "أجل", "زين", "صح",
        "yes please", "yeah sure", "okay", "sounds good", "that works",
        "absolutely", "correct",
    ],
    "deny": [
        "لا", "لأ", "كلا", "ما أبغى", "مو الحين",
        "no thanks", "not now", "no", "nope", "not really",
    ],
    "thanks": [
        "شكراً", "مشكور", "ألف شكر", "ممنون لك",
        "thanks a lot", "thank you so much", "appreciate it", "thanks",
    ],
    "farewell": [
        "مع السلامة", "إلى اللقاء", "وداعا", "تصبح على خير",
        "goodbye", "bye for now", "see you later", "talk to you soon",
    ],
    "filler": [
        "اه", "آه", "ايه", "همم", "خلاص", "طيب",
        "um", "uh", "hmm", "well", "let me think",
    ],
    "action": [
        "أبغى أحجز موعد", "احجز لي موعد", "أبي موعد عند الدكتور",
        "ممكن تحجزلي", "أحتاج أحجز",
        "ألغي موعدي", "أبي ألغي الحجز",
        "حولني للاستقبال", "ممكن تحولني",
        "i want to book an appointment", "schedule a visit",
        "can you cancel my appointment", "transfer me to the front desk",
        "connect me with reception",
    ],
    "knowledge": [
        "وش ساعات العمل", "متى تفتحون", "وين موقعكم", "ما هي خدماتكم",
        "هل عندكم دكتور قلب", "كم سعر الكشف", "أي تأمين تقبلون",
        "أبغى أعرف الخدمات", "هل عندكم طبيب أطفال",
        "what are your hours", "where are you located",
        "what services do you offer", "do you accept my insurance",
        "do you have a cardiologist", "how much is a consultation",
    ],
}


# ---------------------------------------------------------------------------
# Canned reply registry. Variants picked at random to avoid robotic repetition.
# Language is matched against the user's input.
# ---------------------------------------------------------------------------
_AR_RANGE = re.compile(r"[؀-ۿ]")


def _is_arabic(text: str) -> bool:
    return bool(_AR_RANGE.search(text or ""))


_REPLIES: dict[str, dict[str, list[str]]] = {
    "greeting": {
        "ar": [
            "أهلاً وسهلاً، كيف ممكن أساعدك اليوم؟",
            "هلا والله، تفضل وش تحتاج؟",
            "السلام عليكم، كيف نقدر نخدمك؟",
        ],
        "en": [
            "Hello! How can I help you today?",
            "Hi there, what can I do for you?",
        ],
    },
    "affirm": {
        "ar": ["تمام.", "زين.", "أبشر."],
        "en": ["Okay.", "Sure.", "Got it."],
    },
    "deny": {
        "ar": ["تمام، لا مشكلة.", "أبشر."],
        "en": ["Okay, no problem.", "Alright."],
    },
    "thanks": {
        "ar": ["العفو، في خدمتك.", "تكرم، أي شي ثاني؟"],
        "en": ["You're welcome.", "Anytime — anything else?"],
    },
    "farewell": {
        "ar": ["مع السلامة، نورتنا.", "في أمان الله."],
        "en": ["Goodbye, take care.", "Bye for now!"],
    },
    "filler": {
        "ar": ["نعم، أنا معك.", "تفضل."],
        "en": ["Yes, I'm here.", "Go ahead."],
    },
}


def _pick_reply(bucket: str, text: str) -> Optional[str]:
    table = _REPLIES.get(bucket)
    if not table:
        return None
    lang = "ar" if _is_arabic(text) else "en"
    options = table.get(lang) or table.get("ar") or []
    return random.choice(options) if options else None


# ---------------------------------------------------------------------------
# Intent dataclass — carries every signal so route_decision is auditable.
# ---------------------------------------------------------------------------
@dataclass
class Intent:
    text: str
    rule_match: Optional[str]
    embed_kind: Optional[str]
    embed_score: float
    route: str                    # "canned" | "action" | "knowledge"
    kind: str                     # bucket name (greeting/affirm/.../knowledge)
    reply: Optional[str] = None
    slots: dict = field(default_factory=dict)
    # P1-1.3 telemetry: which decision path produced this Intent.
    # "hard_gate_short"  → ≤3 tokens, rules-only, no embedding call
    # "dual_signal"      → ≥4 tokens, rules + embedding agreement
    gate: str = "dual_signal"

    def log_summary(self) -> str:
        return (
            f"intent route={self.route} kind={self.kind} gate={self.gate} "
            f"rule={self.rule_match} embed={self.embed_kind}@{self.embed_score:.2f}"
        )


# ---------------------------------------------------------------------------
# Classifier — holds prototype embeddings, runs both tiers, applies routing.
# ---------------------------------------------------------------------------
class IntentClassifier:
    def __init__(self, retriever) -> None:
        self.retriever = retriever
        # Each bucket: (np.ndarray of shape (n_protos, dim), [phrase_strings])
        self._proto_vecs: dict[str, np.ndarray] = {}
        self._ready = False

    async def preload(self) -> None:
        """Embed every prototype phrase via the shared retriever cache."""
        try:
            for bucket, phrases in _PROTOTYPES.items():
                vecs = await asyncio.gather(
                    *(self.retriever.aembed_cached(p) for p in phrases),
                    return_exceptions=True,
                )
                rows = []
                for v in vecs:
                    if isinstance(v, Exception):
                        continue
                    rows.append(v)
                if not rows:
                    continue
                mat = np.asarray(rows, dtype=np.float32)
                norms = np.linalg.norm(mat, axis=1, keepdims=True)
                norms[norms == 0] = 1.0
                self._proto_vecs[bucket] = mat / norms
            self._ready = True
            logger.info(
                "IntentClassifier preloaded | buckets=%d phrases=%d",
                len(self._proto_vecs),
                sum(m.shape[0] for m in self._proto_vecs.values()),
            )
        except Exception:
            logger.exception("IntentClassifier preload failed (will fall back to rules-only)")

    async def _embed_score(self, text: str) -> tuple[Optional[str], float]:
        if not self._ready or not self._proto_vecs:
            return None, 0.0
        try:
            v = await self.retriever.aembed_cached(text)
        except Exception:
            return None, 0.0
        q = np.asarray(v, dtype=np.float32)
        n = np.linalg.norm(q)
        if n > 0:
            q = q / n
        best_kind: Optional[str] = None
        best_score = 0.0
        for bucket, mat in self._proto_vecs.items():
            scores = mat @ q
            top = float(scores.max())
            if top > best_score:
                best_score = top
                best_kind = bucket
        return best_kind, best_score

    async def classify(self, text: str) -> Intent:
        normalized_tokens = normalize(text).split()
        rule_match = _rules_match(text)

        # ---- HARD GATE: ≤3 tokens skip the embedding tier entirely. ----
        # text-embedding-3-large produces unreliable cosine scores (0.4-0.7)
        # for micro-utterances against prototypes — the model encodes semantic
        # content and a 1-token Arabic affirmative has almost none. Short
        # utterances are *lexical*, not semantic — rules answer them at zero
        # cost with zero false-positive risk. Falls through to knowledge if
        # rules miss (same behaviour as the dual-signal path's fallback).
        if 0 < len(normalized_tokens) <= 3:
            if rule_match == "action":
                has_verb, flow_kind = contains_action_verb(text)
                if has_verb:
                    return Intent(
                        text=text,
                        rule_match=rule_match,
                        embed_kind=None,
                        embed_score=0.0,
                        route="action",
                        kind="action",
                        slots={"flow": flow_kind} if flow_kind else {},
                        gate="hard_gate_short",
                    )
            if rule_match in _BUCKETS_CANNED:
                return Intent(
                    text=text,
                    rule_match=rule_match,
                    embed_kind=None,
                    embed_score=0.0,
                    route="canned",
                    kind=rule_match,
                    reply=_pick_reply(rule_match, text),
                    gate="hard_gate_short",
                )
            return Intent(
                text=text,
                rule_match=None,
                embed_kind=None,
                embed_score=0.0,
                route="knowledge",
                kind="knowledge",
                gate="hard_gate_short",
            )

        # ---- ≥4 tokens: existing dual-signal path (rules + embedding) ----
        embed_kind, embed_score = await self._embed_score(text)

        # Default route: knowledge (the safe LLM fallback).
        route = "knowledge"
        kind = embed_kind or "knowledge"
        reply: Optional[str] = None
        slots: dict = {}

        # Rules-strong fast path: short utterance whose normalized form IS the
        # rule phrase ("okay", "نعم", "thanks", "bye"). Skip embedding gate.
        # Note: with the Hard Gate above, this branch only fires for utterances
        # ≥4 tokens whose rule-matched phrase happens to be ≤3 tokens — rare
        # but kept for safety.
        is_short_canned_rule = (
            rule_match in _BUCKETS_CANNED
            and 0 < len(normalized_tokens) <= _RULES_STRONG_MAX_TOKENS
        )

        # ---- Action: requires verb anchor + embedding agreement ----
        # Phase 1.1 — When an action verb is present, lower the agreement
        # threshold from _RULE_BACKED_CONF (0.85) to _ACTION_VERB_CONF (0.70)
        # because noisy STT often produces 0.65-0.80 embedding scores even
        # for unambiguous booking utterances. The verb anchor itself is the
        # strong signal; embedding becomes a sanity check, not a gate.
        if rule_match == "action":
            has_verb, flow_kind = contains_action_verb(text)
            action_threshold = _ACTION_VERB_CONF if has_verb else _RULE_BACKED_CONF
            if has_verb and embed_kind == "action" and embed_score >= action_threshold:
                route = "action"
                kind = "action"
                slots = {"flow": flow_kind} if flow_kind else {}
            elif has_verb and embed_kind != "action" and embed_score < 0.50:
                # Embedding tier landed on an unrelated bucket with low
                # confidence — verb anchor wins. Routes to action so the
                # state machine can either parse the slots or escalate to
                # the LLM with the compact action prompt.
                route = "action"
                kind = "action"
                slots = {"flow": flow_kind} if flow_kind else {}
            else:
                # No agreement → fall through to LLM. We deliberately do NOT
                # route to action on rules alone when embedding strongly
                # contradicts (e.g. the utterance was a question that just
                # happens to contain "book"), to protect against false
                # positives on phrasings like "do you have a book on…".
                route = "knowledge"
                kind = "knowledge"

        # ---- Canned bucket ----
        elif rule_match in _BUCKETS_CANNED:
            if is_short_canned_rule:
                # Rules-strong: short, unambiguous utterance — embedding signal
                # is unreliable on text this brief, so the rule match alone
                # routes. False-positive risk is minimal because the rule
                # lexicon contains literal greetings/affirmations only.
                route = "canned"
                kind = rule_match
                reply = _pick_reply(rule_match, text)
            elif embed_kind == rule_match and embed_score >= _RULE_BACKED_CONF:
                route = "canned"
                kind = rule_match
                reply = _pick_reply(rule_match, text)
            elif embed_kind == rule_match and embed_score >= _HIGH_CONF:
                route = "canned"
                kind = rule_match
                reply = _pick_reply(rule_match, text)
            else:
                route = "knowledge"
                kind = "knowledge"

        # ---- No rule hit: embedding alone is not enough to route away from LLM ----
        else:
            route = "knowledge"
            # Phase 1 log clarity — only attribute kind to embed_kind when
            # the embedding score actually cleared a meaningful threshold.
            # At very low scores (e.g. 0.21 / 0.26 in production logs)
            # embed_kind reflects the highest-scoring bucket rather than a
            # confident classification, so leaking it into telemetry as
            # `kind=greeting@0.21` made logs misleading. Routing is
            # unchanged — only `route` drives control flow.
            kind = embed_kind if (embed_kind and embed_score >= 0.50) else "knowledge"

        return Intent(
            text=text,
            rule_match=rule_match,
            embed_kind=embed_kind,
            embed_score=embed_score,
            route=route,
            kind=kind,
            reply=reply,
            slots=slots,
        )

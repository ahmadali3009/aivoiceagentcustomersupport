"""
faq.py — FAQ shortcut layer for the BioHealth voice agent.

Many "knowledge" turns are actually structured questions answerable in one
line, not a retrieval problem ("ساعات العمل", "where are you located",
"what insurance do you accept"). This matcher fires before the LLM/RAG path
and returns a canned answer derived from the system prompt — saving the full
LLM round-trip when it's not needed.

Match algorithm mirrors the intent classifier: rules + embedding must agree
(or rules must fire on a strong canonical phrase) before we shortcut. On any
ambiguity we return None and let the knowledge branch run normally.
"""

import asyncio
import logging
import re
from dataclasses import dataclass
from typing import Optional

import numpy as np

from rag.intent import _is_arabic, normalize

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Confidence thresholds. Three-tier:
#
#   HIGH   (0.86) — embedding alone clears this → trust the FAQ even with
#                   no rule signal (production-grade semantic match).
#   MEDIUM (0.75) — embedding alone clears this → still trust the FAQ, but
#                   only when no other entry scored higher. Catches the long
#                   tail of paraphrases that don't quite hit HIGH but are
#                   still unambiguously the same intent (e.g. "what do you
#                   guys do" vs "tell me about the hospital").
#   RULE   (0.78) — legacy rules-fired fast path. Required score when both
#                   a rule phrase matched AND an embedding matched the same
#                   bucket. Kept for backwards compatibility with the
#                   hand-tuned entries that already work in production.
# ---------------------------------------------------------------------------
_FAQ_EMBED_CONF_HIGH   = 0.86
# Phase 1.5 follow-up — bumped from 0.75 to 0.78 after a real-call false
# positive: "tell me about the hospital hours" matched id=overview at 0.75
# (the entry's prototype "tell me about the hospital" is broad enough to
# absorb any "tell me about the hospital ___" variant). The fix has two
# parts: (a) tighter threshold here, (b) MEDIUM tier defers to a rule
# match when rule_entry and embed_id disagree (see match() below).
_FAQ_EMBED_CONF_MEDIUM = 0.78
_FAQ_RULE_CONF         = 0.78

# Doctor-name strong-rule fast path: when a rule phrase matches a doctor's
# actual first name (any language) on a short utterance like "About Sara" or
# "Tell me about Ahmed", trust the rule alone — embedding similarity is
# unreliable on 2–3 token utterances (cold scores ~0.4–0.5 even for obvious
# matches), and waiting for embedding agreement on first-name lookups
# loses the FAQ shortcut for the most common doctor query shape.
_FAQ_DOCTOR_NAMES: set[str] = {
    "ahmed", "احمد", "أحمد",
    "sara", "sarah", "سارة", "سارا",
    "khalid", "خالد",
    "layla", "ليلى",
    "omar", "عمر",
}
_FAQ_RULES_STRONG_MAX_TOKENS = 5


# ---------------------------------------------------------------------------
# FAQ registry. Each entry has rule keywords, prototype phrases for embedding,
# and a localized answer. Answers are written for spoken delivery — numbers
# spelled out, no markdown — matching the voice-style rules in the system
# prompt at agent.py:165–172.
# ---------------------------------------------------------------------------
@dataclass
class FaqEntry:
    id: str
    rule_phrases: list[str]      # whole-word substring match on normalized text
    prototypes: list[str]        # embedded for cosine match
    answer_ar: str
    answer_en: str


@dataclass
class FaqAnswer:
    id: str
    reply: str


_FAQ_ENTRIES: list[FaqEntry] = [
    # ----------------------------------------------------------------------
    # Semantic-first entry (production shape). Empty rule_phrases on purpose:
    # this entry routes ONLY by embedding cosine against the canonical
    # prototypes below. This is the structure all new entries should adopt.
    # New tenants will eventually populate this list automatically from their
    # uploaded knowledge base; for now we hand-author 3-5 distinctive
    # prototypes per intent and let cosine handle the long tail of phrasings
    # ("tell me about X" / "what is X" / "give me an overview" / etc.).
    # ----------------------------------------------------------------------
    FaqEntry(
        id="overview",
        rule_phrases=[],
        prototypes=[
            "tell me about the hospital",
            "tell me about the clinic",
            "what is biohealth",
            "give me an overview of the center",
            "general information about you",
            "كلمني عن المركز",
            "وش هي بيوهيلث",
            "عطني نبذة عن العيادة",
        ],
        answer_ar=(
            "بيوهيلث مركز طبي متعدد التخصصات في حي الملك عبدالله المالي بالرياض. "
            "نشتغل من السبت إلى الخميس من الثامنة صباحاً حتى العاشرة مساءً، "
            "والجمعة من الثانية ظهراً حتى العاشرة مساءً، وعندنا وحدة طوارئ على مدار اليوم. "
            "تبغى تعرف عن قسم معيّن أو دكتور؟"
        ),
        answer_en=(
            "BioHealth is a multi-specialty medical center in the King Abdullah Financial District in Riyadh. "
            "We're open Saturday through Thursday from eight in the morning until ten at night, "
            "and Fridays from two in the afternoon until ten at night, with a twenty-four-hour urgent care unit on site. "
            "Would you like to know about a specific department or doctor?"
        ),
    ),
    FaqEntry(
        id="hours",
        rule_phrases=[
            "ساعات العمل", "متى تفتحون", "متى تفتح", "متى تسكرون",
            "وقت الدوام", "ايش الدوام", "وش ساعات", "ساعات", "الدوام",
            "what are your hours", "what are the hours", "when are you open",
            "opening hours", "business hours", "working hours",
            "hours", "your hours", "the hours", "doctor hours", "doctors hours",
            "clinic hours", "center hours",
            "tell me about the hours", "tell me about your hours",
            "tell me about the doctor hours", "tell me about doctor hours",
            "what time do you open", "what time do you close",
            "when do you open", "when do you close",
        ],
        prototypes=[
            "وش ساعات العمل عندكم", "متى تفتحون", "متى يفتح المركز",
            "ساعات الدوام", "ساعات الاستقبال",
            "what are your opening hours", "when do you open and close",
            "what time do you open", "are you open today",
            "tell me about your hours", "tell me about the doctor hours",
        ],
        answer_ar=(
            "نحن مفتوحون من السبت إلى الخميس من الساعة الثامنة صباحاً حتى العاشرة مساءً، "
            "ويوم الجمعة من الساعة الثانية ظهراً حتى العاشرة مساءً."
        ),
        answer_en=(
            "We're open Saturday through Thursday from eight in the morning until ten at night, "
            "and on Fridays from two in the afternoon until ten at night."
        ),
    ),
    FaqEntry(
        id="location",
        rule_phrases=[
            "وين موقعكم", "وين انتم", "اين موقعكم", "أين موقعكم",
            "وين تقعون", "موقع المركز", "العنوان",
            "where are you located", "where are you", "your location",
            "your address", "how do i get to you",
        ],
        prototypes=[
            "وين موقعكم", "وين تقع العيادة", "العنوان عندكم",
            "where is your clinic located", "what's your address",
            "how do I find you",
        ],
        answer_ar=(
            "نحن في حي الملك عبدالله المالي على طريق الملك فهد في الرياض."
        ),
        answer_en=(
            "We're located in the King Abdullah Financial District on King Fahad Road in Riyadh."
        ),
    ),
    FaqEntry(
        id="phone",
        rule_phrases=[
            "رقم التواصل", "رقم الهاتف", "رقم الجوال", "رقمكم",
            "phone number", "contact number", "your number",
            "how do i call", "phone",
        ],
        prototypes=[
            "وش رقم التواصل", "أبغى رقم العيادة", "رقم الاستقبال",
            "what is your phone number", "how can I contact you",
        ],
        answer_ar=(
            "تقدرون توصلون فينا على الرقم زائد تسعمائة وستة وستين، "
            "إحدى عشر، اثنين ثلاثة أربعة، خمسة ستة سبعة ثمانية."
        ),
        answer_en=(
            "You can reach us at plus nine six six, eleven, "
            "two three four, five six seven eight."
        ),
    ),
    FaqEntry(
        id="insurance",
        rule_phrases=[
            "ايش التامين", "أيش التأمين", "وش التأمين", "وش التامين",
            "تأمين", "التامين تقبلون", "تقبلون تأمين",
            "بوبا", "التعاونية", "ميدغلف", "أكسا", "ملاذ",
            "what insurance", "which insurance", "do you accept insurance",
            "insurance providers", "insurance",
            "bupa", "bupa arabia", "bupa arabic",
            "tawuniya", "medgulf", "axa", "axa cooperative", "malath",
            "do you accept bupa", "do you accept tawuniya", "do you accept medgulf",
            "do you accept axa", "do you accept malath",
            "do you take bupa", "do you take tawuniya", "do you take insurance",
            "accept my insurance",
        ],
        prototypes=[
            "أي تأمين تقبلون", "هل تقبلون تأميني", "وش شركات التأمين عندكم",
            "هل تقبلون بوبا", "هل تقبلون التعاونية",
            "what insurance plans do you accept", "do you take my insurance",
            "do you accept bupa", "do you accept tawuniya",
            "is bupa accepted", "is my insurance accepted",
        ],
        answer_ar=(
            "نقبل جميع شركات التأمين الكبيرة في السعودية، "
            "بما فيها بوبا العربية، التعاونية، ميدغلف، أكسا، وملاذ للتأمين. "
            "إذا تبغى تتأكد من تغطيتك، الأفضل تتواصل مع شركة التأمين أو تزور قسم الفوترة عندنا."
        ),
        answer_en=(
            "We accept all major Saudi insurance providers, including Bupa Arabia, "
            "Tawuniya, MedGulf, AXA Cooperative, and Malath Insurance. "
            "To confirm your coverage, it's best to call your insurer or visit our billing desk."
        ),
    ),
    FaqEntry(
        id="departments",
        rule_phrases=[
            "ايش الاقسام", "أيش الأقسام", "وش الأقسام", "الأقسام عندكم",
            "التخصصات", "الأقسام الموجودة",
            "what departments", "what specialties", "what specialties do you have",
            "list of departments",
        ],
        prototypes=[
            "ايش الاقسام عندكم", "وش التخصصات الموجودة",
            "what specialties do you offer", "which departments are available",
        ],
        answer_ar=(
            "عندنا أقسام الطب العام، القلب، العظام، الأطفال، الجلدية، "
            "صحة المرأة والولادة، الأسنان، العيون، والأشعة والتصوير الطبي."
        ),
        answer_en=(
            "We have General Medicine, Cardiology, Orthopedics, Pediatrics, "
            "Dermatology, Women's Health and Obstetrics, Dental, Ophthalmology, "
            "and Radiology and Imaging."
        ),
    ),
    FaqEntry(
        id="booking_process",
        rule_phrases=[
            "كيف احجز", "كيف أحجز", "طريقة الحجز", "كيف الحجز", "وش اللي احتاجه للحجز",
            "وش الإجراءات", "وش العملية للحجز",
            "how do i book", "how do i make an appointment", "how does booking work",
            "what do you need to book", "what do i need for an appointment",
            "what's the process to book", "booking process",
        ],
        prototypes=[
            "كيف أحجز موعد", "وش اللي تحتاجونه عشان أحجز", "طريقة الحجز",
            "how do i book an appointment", "what do you need to book me in",
            "what's the booking process",
        ],
        answer_ar=(
            "للحجز نحتاج ثلاث أشياء فقط: الاسم الكامل، الدكتور أو القسم اللي تبغاه، "
            "والتاريخ والوقت اللي يناسبك. بعدها يأتيك تأكيد عبر رسالة نصية خلال ساعتين. "
            "وللطلبات العاجلة في نفس اليوم تواصل مع الاستقبال على التحويلة مائة."
        ),
        answer_en=(
            "To book, we just need three things: your full name, the doctor or department you'd like, "
            "and your preferred date and time. You'll get a confirmation by SMS within two hours. "
            "For urgent same-day appointments, the front desk on extension one zero zero can help."
        ),
    ),
    FaqEntry(
        id="doctor_cardiology",
        rule_phrases=[
            "دكتور قلب", "طبيب قلب", "قلب", "احمد الراشدي", "الراشدي",
            "احمد", "أحمد", "الدكتور احمد", "الدكتور أحمد", "عن احمد", "عن أحمد",
            "cardiologist", "heart doctor", "dr ahmed", "al-rashidi", "al rashidi",
            "ahmed", "doctor ahmed", "about ahmed", "the doctor ahmed",
            "doctor named ahmed", "doctor name ahmed",
        ],
        prototypes=[
            "هل عندكم دكتور قلب", "ابغى موعد قلب", "متى الدكتور أحمد متاح",
            "أبغى أعرف عن الدكتور أحمد", "كلمني عن الدكتور أحمد",
            "do you have a cardiologist", "is doctor ahmed available",
            "when does the cardiology doctor work",
            "tell me about ahmed", "about doctor ahmed", "who is ahmed",
        ],
        answer_ar=(
            "نعم، الدكتور أحمد الراشدي استشاري قلب وعنده أكثر من عشرين سنة خبرة. "
            "متاح يوم الأحد والثلاثاء والخميس من الساعة التاسعة صباحاً حتى الثالثة عصراً، "
            "والتحويلة رقمها مائة وواحد."
        ),
        answer_en=(
            "Yes, Doctor Ahmed Al-Rashidi is a consultant cardiologist with over twenty years of experience. "
            "He's available Sunday, Tuesday, and Thursday from nine in the morning until three in the afternoon, "
            "on extension one zero one."
        ),
    ),
    FaqEntry(
        id="doctor_pediatrics",
        rule_phrases=[
            "دكتور اطفال", "دكتور أطفال", "طبيب اطفال", "أطفال",
            "ليلى ناصر", "نصير",
            "ليلى", "الدكتورة ليلى", "عن ليلى",
            "pediatrician", "kids doctor", "children doctor",
            "dr layla", "dr nasser",
            "layla", "doctor layla", "about layla", "the doctor layla",
            "doctor named layla", "doctor name layla",
        ],
        prototypes=[
            "هل عندكم دكتور أطفال", "متى الدكتورة ليلى",
            "أبغى أعرف عن الدكتورة ليلى", "كلمني عن الدكتورة ليلى",
            "do you have a pediatrician", "when does the pediatrician work",
            "tell me about layla", "about doctor layla", "who is layla",
        ],
        answer_ar=(
            "نعم، الدكتورة ليلى ناصر طبيبة أطفال وتشوف الأطفال من المواليد حتى ست عشرة سنة. "
            "متاحة كل يوم ما عدا الجمعة، من التاسعة صباحاً حتى الخامسة مساءً، "
            "والتحويلة مائة وأربعة."
        ),
        answer_en=(
            "Yes, Doctor Layla Nasser is a pediatrician who sees children from newborns up to sixteen years old. "
            "She's available every day except Friday, from nine in the morning until five in the evening, "
            "on extension one zero four."
        ),
    ),
    FaqEntry(
        id="doctor_dermatology",
        rule_phrases=[
            "دكتور جلدية", "طبيب جلدية", "جلدية", "بشرة",
            "عمر بكر",
            "عمر", "الدكتور عمر", "عن عمر",
            "dermatologist", "skin doctor", "dr omar", "dr bakr",
            "omar", "doctor omar", "about omar", "the doctor omar",
            "doctor named omar", "doctor name omar",
        ],
        prototypes=[
            "هل عندكم دكتور جلدية", "متى الدكتور عمر",
            "أبغى أعرف عن الدكتور عمر", "كلمني عن الدكتور عمر",
            "do you have a dermatologist", "skin specialist",
            "tell me about omar", "about doctor omar", "who is omar",
        ],
        answer_ar=(
            "نعم، الدكتور عمر بكر استشاري جلدية. "
            "متاح يوم الثلاثاء والأربعاء والسبت من الحادية عشرة صباحاً حتى السابعة مساءً، "
            "والتحويلة مائة وخمسة."
        ),
        answer_en=(
            "Yes, Doctor Omar Bakr is a dermatologist and skin specialist. "
            "He's available Tuesday, Wednesday, and Saturday from eleven in the morning until seven in the evening, "
            "on extension one zero five."
        ),
    ),
    FaqEntry(
        id="doctor_orthopedics",
        rule_phrases=[
            "دكتور عظام", "طبيب عظام", "عظام", "خالد منصور",
            "خالد", "الدكتور خالد", "عن خالد",
            "orthopedic", "bone doctor", "dr khalid", "dr mansour",
            "khalid", "doctor khalid", "about khalid", "the doctor khalid",
            "doctor named khalid", "doctor name khalid",
        ],
        prototypes=[
            "هل عندكم دكتور عظام", "متى الدكتور خالد",
            "أبغى أعرف عن الدكتور خالد", "كلمني عن الدكتور خالد",
            "do you have an orthopedist", "knee doctor",
            "tell me about khalid", "about doctor khalid", "who is khalid",
        ],
        answer_ar=(
            "نعم، الدكتور خالد منصور استشاري جراحة عظام، متخصص في إصابات الرياضة وعمليات استبدال المفاصل. "
            "متاح يوم السبت والاثنين من الثامنة صباحاً حتى الثانية ظهراً، "
            "والتحويلة مائة وثلاثة."
        ),
        answer_en=(
            "Yes, Doctor Khalid Mansour is a consultant orthopedic surgeon specializing in sports injuries and joint replacement. "
            "He's available Saturday and Monday from eight in the morning until two in the afternoon, "
            "on extension one zero three."
        ),
    ),
    FaqEntry(
        id="doctor_obgyn",
        rule_phrases=[
            "دكتورة نساء", "طبيبة نساء", "نساء وولادة", "ولادة",
            "سارة العتيبي", "العتيبي",
            "سارة", "سارا", "الدكتورة سارة", "عن سارة",
            "ob-gyn", "obgyn", "obstetrician", "women's health doctor",
            "dr sara", "dr al-otaibi", "al otaibi",
            "sara", "sarah", "doctor sara", "about sara", "the doctor sara",
            "doctor named sara", "doctor name sara",
        ],
        prototypes=[
            "هل عندكم دكتورة نساء", "متى الدكتورة سارة",
            "أبغى أعرف عن الدكتورة سارة", "كلمني عن الدكتورة سارة",
            "do you have a women's health doctor", "obstetrician",
            "tell me about sara", "about doctor sara", "who is sara",
        ],
        answer_ar=(
            "نعم، الدكتورة سارة العتيبي أخصائية صحة المرأة والولادة. "
            "تشوف المراجعات من الاثنين إلى الأربعاء من العاشرة صباحاً حتى السادسة مساءً، "
            "والتحويلة مائة واثنين."
        ),
        answer_en=(
            "Yes, Doctor Sara Al-Otaibi is a specialist in women's health and obstetrics. "
            "She sees patients Monday through Wednesday from ten in the morning until six in the evening, "
            "on extension one zero two."
        ),
    ),
]


class FaqMatcher:
    def __init__(self, retriever) -> None:
        self.retriever = retriever
        self._proto_vecs: dict[str, np.ndarray] = {}    # faq_id → matrix
        self._ready = False

    async def preload(self) -> None:
        try:
            for entry in _FAQ_ENTRIES:
                vecs = await asyncio.gather(
                    *(self.retriever.aembed_cached(p) for p in entry.prototypes),
                    return_exceptions=True,
                )
                rows = [v for v in vecs if not isinstance(v, Exception)]
                if not rows:
                    continue
                mat = np.asarray(rows, dtype=np.float32)
                norms = np.linalg.norm(mat, axis=1, keepdims=True)
                norms[norms == 0] = 1.0
                self._proto_vecs[entry.id] = mat / norms
            self._ready = True
            logger.info(
                "FaqMatcher preloaded | entries=%d phrases=%d",
                len(self._proto_vecs),
                sum(m.shape[0] for m in self._proto_vecs.values()),
            )
        except Exception:
            logger.exception("FaqMatcher preload failed (will fall back to rules-only)")

    def _rule_hit(self, text: str) -> Optional[FaqEntry]:
        n = normalize(text)
        if not n:
            return None
        for entry in _FAQ_ENTRIES:
            for phrase in entry.rule_phrases:
                p = normalize(phrase)
                if not p:
                    continue
                if " " in p:
                    if p in n:
                        return entry
                else:
                    if p in n.split():
                        return entry
        return None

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
        best_id: Optional[str] = None
        best_score = 0.0
        for fid, mat in self._proto_vecs.items():
            s = float((mat @ q).max())
            if s > best_score:
                best_score = s
                best_id = fid
        return best_id, best_score

    async def match(self, text: str) -> Optional[FaqAnswer]:
        """Three-tier semantic-first router.

        Order of operations:
          1. Doctor-name strong-rule fast path — short utterances containing
             a doctor's first name skip the embedding RTT entirely.
          2. Embedding cosine vs every entry's prototypes (one shared call).
          3. HIGH tier (≥0.86) → trust the embedding match, no rule needed.
             This is the production-grade semantic path; new entries with
             empty rule_phrases lists rely on it exclusively.
          4. RULE-backed tier — if a rule phrase also matched and the rule
             entry == the embedding's top entry at ≥0.78, trust it. Lets
             legacy hand-tuned entries hit on shorter utterances.
          5. MEDIUM tier (≥0.75) → trust the embedding match alone. Catches
             the long tail of paraphrases that don't reach HIGH but are
             still unambiguously the same intent. This tier is what makes
             the system tolerant to STT errors and dialect variation.
          6. Otherwise → fall through to LLM/RAG.
        """
        rule_entry = self._rule_hit(text)

        # 1) Doctor-name strong-rule fast path.
        if rule_entry is not None and rule_entry.id.startswith("doctor_"):
            n = normalize(text)
            tokens = n.split()
            if len(tokens) <= _FAQ_RULES_STRONG_MAX_TOKENS and (
                set(tokens) & _FAQ_DOCTOR_NAMES
            ):
                logger.info(
                    "FAQ match | tier=doctor_strong_rule | id=%s | text=%r",
                    rule_entry.id, text[:80],
                )
                return self._answer_for(rule_entry, text)

        # 2) Embedding scoring against every entry's prototypes.
        embed_id, embed_score = await self._embed_score(text)

        # 3) HIGH tier — semantic-only, production path.
        if embed_id is not None and embed_score >= _FAQ_EMBED_CONF_HIGH:
            entry = self._entry_by_id(embed_id)
            if entry is not None:
                logger.info(
                    "FAQ match | tier=high (%.2f) | id=%s | text=%r",
                    embed_score, entry.id, text[:80],
                )
                return self._answer_for(entry, text)

        # 4) RULE-backed tier — both signals agree, lower bar.
        if (
            rule_entry is not None
            and embed_id == rule_entry.id
            and embed_score >= _FAQ_RULE_CONF
        ):
            logger.info(
                "FAQ match | tier=rule_backed (%.2f) | id=%s | text=%r",
                embed_score, rule_entry.id, text[:80],
            )
            return self._answer_for(rule_entry, text)

        # 5) MEDIUM tier — semantic-only, lower confidence. Catches
        # paraphrases / STT errors that don't quite reach HIGH but are
        # still distinctively the same intent. This is the tier that
        # makes the system handle "tell me about the hospital details"
        # without hand-coded rule phrases.
        #
        # Phase 1.5 follow-up — when a rule_entry was matched but the
        # embedding tier landed on a DIFFERENT entry, do NOT fire MEDIUM
        # on the embedding winner. The rule tier is a strong explicit
        # signal; letting MEDIUM override it produced false positives
        # like "tell me about the hospital hours" routing to id=overview
        # because `overview` prototypes ("tell me about the hospital")
        # outscored `hours` prototypes at the embedding level. When the
        # signals disagree, fall through to LLM/RAG so the model can
        # reason about the actual question.
        if (
            embed_id is not None
            and embed_score >= _FAQ_EMBED_CONF_MEDIUM
            and (rule_entry is None or embed_id == rule_entry.id)
        ):
            entry = self._entry_by_id(embed_id)
            if entry is not None:
                logger.info(
                    "FAQ match | tier=medium (%.2f) | id=%s | text=%r",
                    embed_score, entry.id, text[:80],
                )
                return self._answer_for(entry, text)

        # 6) Below all thresholds → let LLM/RAG handle it.
        if embed_id is not None:
            logger.info(
                "FAQ no match | best=%s@%.2f (below medium=%.2f) | text=%r",
                embed_id, embed_score, _FAQ_EMBED_CONF_MEDIUM, text[:80],
            )
        return None

    def _entry_by_id(self, fid: str) -> Optional[FaqEntry]:
        for e in _FAQ_ENTRIES:
            if e.id == fid:
                return e
        return None

    def _answer_for(self, entry: FaqEntry, text: str) -> FaqAnswer:
        reply = entry.answer_ar if _is_arabic(text) else entry.answer_en
        return FaqAnswer(id=entry.id, reply=reply)

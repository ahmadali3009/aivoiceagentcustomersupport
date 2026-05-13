"""
action_flow.py — Deterministic state machines for caller actions.

Replaces the LLM in the hot path of structured tasks (booking, cancellation,
transfer). Each flow is a small slot-filling state machine that:

  * normalizes raw STT input via rag.action_flow_normalize
  * fills one slot per turn, re-prompting on low confidence
  * speaks prompts directly via session.say (TTS-only, no LLM round-trip)
  * escalates to the LLM after 2 failed attempts on any slot

Flows are managed by ActionFlowManager which the agent holds as a singleton
per session. The manager is also responsible for resetting the active flow
when the caller switches intent mid-conversation (plan §2.5).
"""

from __future__ import annotations

import asyncio
import logging
import random
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional

from rag.action_flow_normalize import (
    Parsed,
    parse_date,
    parse_doctor_or_dept,
    parse_name,
    parse_time,
)
from rag.intent import _is_arabic

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result types — handle() returns one of these per turn.
# ---------------------------------------------------------------------------
class FlowResult:
    CONTINUE = "continue"
    COMPLETED = "completed"
    ESCALATE = "escalate"


_MAX_SLOT_ATTEMPTS = 2


# ---------------------------------------------------------------------------
# Localized prompts. Each value is (ar_variants, en_variants).
# ---------------------------------------------------------------------------
_PROMPTS: dict[str, tuple[list[str], list[str]]] = {
    "booking_intro": (
        ["تمام، يسعدنا نحجز لك. ", "أبشر، نبدأ الحجز. "],
        ["Sure, let's get that booked. ", "Of course, I'll help you book. "],
    ),
    "ask_name": (
        ["تكرّم بالاسم الكريم؟", "وش اسمك الكريم؟"],
        ["What's your name, please?", "May I have your full name?"],
    ),
    "ask_doctor": (
        ["مع أي دكتور أو قسم تبغى الموعد؟", "أي تخصص أو دكتور تفضّل؟"],
        ["Which doctor or department would you like?", "Any specific doctor or specialty?"],
    ),
    "ask_date": (
        ["أي يوم يناسبك؟", "متى تحب يكون الموعد؟"],
        ["What date works for you?", "Which day would you prefer?"],
    ),
    "ask_time": (
        ["أي وقت تفضّل؟", "في وقت معيّن يناسبك؟"],
        ["What time would you prefer?", "Any preferred time?"],
    ),
    "reprompt_name": (
        ["ما لقطت اسمك تمام، تقدر تعيده؟", "ممكن تعيد الاسم لو سمحت؟"],
        ["I didn't catch your name, could you repeat it?", "Sorry, can you say your name again?"],
    ),
    "reprompt_doctor": (
        ["تقدر تذكر اسم الدكتور أو القسم؟", "أي قسم بالضبط؟ مثلاً قلب أو أطفال."],
        ["Could you tell me the doctor's name or department?", "Which department — for example cardiology or pediatrics?"],
    ),
    "reprompt_date": (
        ["أي يوم بالضبط؟ مثلاً بكرة أو الأحد القادم.", "ممكن توضّح اليوم؟"],
        ["Which day exactly? For example tomorrow, or next Sunday.", "Could you clarify the date?"],
    ),
    "reprompt_time": (
        ["أي وقت تفضّل؟ مثلاً عشرة الصبح أو بعد العصر.", "ممكن تذكر الوقت؟"],
        ["What time would you like? For example ten in the morning, or after noon.", "Could you say the time?"],
    ),
    "ask_cancel_id": (
        ["تكرّم بالاسم وتاريخ الموعد اللي تبغى تلغيه.", "أي حجز تبغى تلغي؟ اذكر الاسم والتاريخ."],
        ["Please give me the name on the booking and the date.", "Which booking would you like to cancel? Name and date please."],
    ),
    "transfer_announce": (
        ["تمام، أحوّلك للاستقبال الحين، خل خطك.", "أبشر، أحوّلك على طول."],
        ["Sure, I'm transferring you to the front desk now, please hold.", "Of course, transferring you now."],
    ),
}


def _pick(prompt_id: str, lang: str) -> str:
    ar, en = _PROMPTS[prompt_id]
    options = ar if lang == "ar" else en
    return random.choice(options)


# ---------------------------------------------------------------------------
# Persistence callback contract: called once per completed booking/cancellation.
# Async, fire-and-forget — must not raise into the call path.
# ---------------------------------------------------------------------------
PersistenceCallback = Callable[[dict], Awaitable[None]]


@dataclass
class _BaseFlow:
    session: Any
    persistence: Optional[PersistenceCallback] = None
    # Manager is set when a flow is constructed by ActionFlowManager.handle()
    # so flows can fire-and-forget the persistence call through the manager's
    # task registry (prevents GC mid-flight + honors session_closing guard).
    manager: Optional["ActionFlowManager"] = None
    lang: str = "ar"
    slots: dict = field(default_factory=dict)
    attempts: dict = field(default_factory=dict)

    def kind(self) -> str:
        raise NotImplementedError

    def state(self) -> dict:
        return {"slots": dict(self.slots), "attempts": dict(self.attempts)}

    async def _say(self, prompt_id: str, prefix_id: Optional[str] = None) -> None:
        text = ""
        if prefix_id:
            text = _pick(prefix_id, self.lang) + " "
        text += _pick(prompt_id, self.lang)
        await self.session.say(text, allow_interruptions=True)

    def _bump_attempt(self, slot: str) -> int:
        self.attempts[slot] = self.attempts.get(slot, 0) + 1
        return self.attempts[slot]


# ---------------------------------------------------------------------------
# Booking flow — caller_name → doctor_or_dept → preferred_date → preferred_time
# ---------------------------------------------------------------------------
class BookingFlow(_BaseFlow):
    SLOTS = ["caller_name", "doctor_or_dept", "preferred_date", "preferred_time"]

    def kind(self) -> str:
        return "booking"

    def _first_missing(self) -> Optional[str]:
        for s in self.SLOTS:
            if s not in self.slots:
                return s
        return None

    async def handle(self, text: str) -> str:
        # Adopt caller language from the first non-empty text we see.
        if text and not self.slots:
            self.lang = "ar" if _is_arabic(text) else "en"

        if not self.slots and not text.strip():
            await self._say("ask_name", prefix_id="booking_intro")
            self.slots["__started__"] = True
            return FlowResult.CONTINUE

        if "__started__" in self.slots and len(self.slots) == 1:
            # First real reply since intro — interpret as name
            parsed = parse_name(text)
            return await self._fill_or_reprompt("caller_name", parsed, "ask_name", "reprompt_name")

        next_slot = self._first_missing_real()
        if next_slot is None:
            return await self._confirm_and_save()

        # We previously asked for next_slot; user just replied.
        parsed = self._parse_for(next_slot, text)
        prompt_id = f"ask_{self._prompt_key(next_slot)}"
        reprompt_id = f"reprompt_{self._prompt_key(next_slot)}"
        return await self._fill_or_reprompt(next_slot, parsed, prompt_id, reprompt_id)

    def _prompt_key(self, slot: str) -> str:
        return {
            "caller_name": "name",
            "doctor_or_dept": "doctor",
            "preferred_date": "date",
            "preferred_time": "time",
        }[slot]

    def _parse_for(self, slot: str, text: str) -> Parsed:
        if slot == "caller_name":
            return parse_name(text)
        if slot == "doctor_or_dept":
            return parse_doctor_or_dept(text)
        if slot == "preferred_date":
            return parse_date(text)
        if slot == "preferred_time":
            return parse_time(text)
        return Parsed.fail()

    def _first_missing_real(self) -> Optional[str]:
        for s in self.SLOTS:
            if s not in self.slots:
                return s
        return None

    async def _fill_or_reprompt(
        self,
        slot: str,
        parsed: Parsed,
        prompt_id: str,
        reprompt_id: str,
    ) -> str:
        if parsed.confidence >= 0.7:
            self.slots[slot] = parsed.value
            self.attempts.pop(slot, None)
            next_slot = self._first_missing_real()
            if next_slot is None:
                return await self._confirm_and_save()
            await self._say(f"ask_{self._prompt_key(next_slot)}")
            return FlowResult.CONTINUE

        attempts = self._bump_attempt(slot)
        if attempts >= _MAX_SLOT_ATTEMPTS:
            logger.info(
                "BookingFlow escalating to LLM | slot=%s after %d failed attempts",
                slot, attempts,
            )
            return FlowResult.ESCALATE

        await self._say(reprompt_id)
        return FlowResult.CONTINUE

    async def _confirm_and_save(self) -> str:
        record = {
            "kind": "booking",
            "caller_name": self.slots.get("caller_name"),
            "doctor_or_dept": self.slots.get("doctor_or_dept"),
            "preferred_date": str(self.slots.get("preferred_date")),
            "preferred_time": self.slots.get("preferred_time"),
        }
        # Fire-and-forget through the manager's task registry so a slow
        # Airtable response cannot delay the spoken confirmation or the
        # caller's next turn. The registry also prevents GC of the in-flight
        # task and lets on_shutdown drain it if the call ends immediately.
        if self.manager is not None:
            self.manager.schedule_persistence(record)
        elif self.persistence is not None:
            # Defensive fallback: no manager wired up (legacy callers / tests).
            # Still schedule fire-and-forget rather than blocking.
            try:
                asyncio.create_task(self.persistence(record))
            except Exception:
                logger.exception("BookingFlow persistence schedule failed (non-fatal)")

        # Spoken confirmation. Numbers spelled where possible.
        target = record["doctor_or_dept"]
        target_str = _format_doctor_or_dept(target, self.lang)
        date_str = record["preferred_date"]
        time_str = record["preferred_time"]
        if self.lang == "ar":
            msg = (
                f"تمام، سجّلنا الطلب: حجز مع {target_str} يوم {date_str} الساعة {time_str}. "
                f"بنرسل لك تأكيد على الجوال خلال ساعتين، إن شاء الله."
            )
        else:
            msg = (
                f"Got it — booking with {target_str} on {date_str} at {time_str}. "
                f"You'll receive an SMS confirmation within two hours."
            )
        await self.session.say(msg, allow_interruptions=True)
        return FlowResult.COMPLETED


def _format_doctor_or_dept(value: Any, lang: str) -> str:
    if isinstance(value, dict):
        if value.get("kind") == "any":
            return "أي دكتور متاح" if lang == "ar" else "any available doctor"
        if value.get("kind") == "doctor":
            return value.get("name") or value.get("id") or ""
        if value.get("kind") == "dept":
            return value.get("id", "")
    return str(value or "")


# ---------------------------------------------------------------------------
# Cancellation flow — collects (name, date) once, then persists.
# ---------------------------------------------------------------------------
class CancellationFlow(_BaseFlow):
    def kind(self) -> str:
        return "cancel"

    async def handle(self, text: str) -> str:
        if text and "name" not in self.slots and "date" not in self.slots:
            self.lang = "ar" if _is_arabic(text) else "en"

        # Try to extract both name and date from a single utterance first.
        if "name" not in self.slots:
            np = parse_name(text)
            if np.confidence >= 0.7:
                self.slots["name"] = np.value
        if "date" not in self.slots:
            dp = parse_date(text)
            if dp.confidence >= 0.7:
                self.slots["date"] = dp.value

        if "name" in self.slots and "date" in self.slots:
            record = {
                "kind": "cancel",
                "caller_name": self.slots["name"],
                "date": str(self.slots["date"]),
            }
            # Fire-and-forget — see BookingFlow._confirm_and_save for rationale.
            if self.manager is not None:
                self.manager.schedule_persistence(record)
            elif self.persistence is not None:
                try:
                    asyncio.create_task(self.persistence(record))
                except Exception:
                    logger.exception("CancellationFlow persistence schedule failed (non-fatal)")
            msg = (
                "تمام، سجّلنا طلب الإلغاء وبنرسل لك تأكيد بالرسالة."
                if self.lang == "ar"
                else "Done — your cancellation request has been recorded and confirmed by SMS."
            )
            await self.session.say(msg, allow_interruptions=True)
            return FlowResult.COMPLETED

        attempts = self._bump_attempt("cancel_id")
        if attempts >= _MAX_SLOT_ATTEMPTS:
            logger.info("CancellationFlow escalating to LLM")
            return FlowResult.ESCALATE

        await self._say("ask_cancel_id")
        return FlowResult.CONTINUE


# ---------------------------------------------------------------------------
# Transfer flow — single-turn announce + (delegated) SIP transfer.
# ---------------------------------------------------------------------------
class TransferFlow(_BaseFlow):
    def kind(self) -> str:
        return "transfer"

    async def handle(self, text: str) -> str:
        if text:
            self.lang = "ar" if _is_arabic(text) else "en"
        await self._say("transfer_announce")
        # SIP transfer wiring lives in the agent (it has access to the room).
        # The agent inspects the completed transfer flow's record and acts on it.
        return FlowResult.COMPLETED


# ---------------------------------------------------------------------------
# Manager — singleton per session, holds the currently active flow.
# ---------------------------------------------------------------------------
class ActionFlowManager:
    def __init__(
        self,
        session: Any,
        persistence_callback: Optional[PersistenceCallback] = None,
    ) -> None:
        self.session = session
        self.persistence = persistence_callback
        self.active_flow: Optional[_BaseFlow] = None
        # §5.2 — registry of in-flight persistence tasks. asyncio holds only a
        # weak reference to a task created by create_task(), so the handle MUST
        # be retained or the task can be garbage-collected mid-await. Tasks
        # remove themselves on completion via add_done_callback(discard).
        self._bg_tasks: set[asyncio.Task] = set()
        # §5.3 — once the session is closing, refuse new persistence schedules
        # so we don't enqueue work that will be torn down mid-flight.
        self._session_closing: bool = False

    def has_active(self) -> bool:
        return self.active_flow is not None

    def active_kind(self) -> Optional[str]:
        return self.active_flow.kind() if self.active_flow else None

    def abandon(self, reason: str) -> None:
        if self.active_flow is None:
            return
        logger.info(
            "ActionFlow abandoned | flow=%s reason=%s state=%s",
            self.active_flow.kind(), reason, self.active_flow.state(),
        )
        self.active_flow = None

    def schedule_persistence(self, record: dict) -> None:
        """Fire-and-forget the persistence callback with task tracking.

        Hot path: called from BookingFlow / CancellationFlow once a record
        is ready. Returns immediately so the caller can speak the spoken
        confirmation without waiting on Airtable. The task lives in
        self._bg_tasks until it completes (or until aclose drains it).
        """
        if self.persistence is None:
            return
        if self._session_closing:
            logger.warning(
                "ActionFlowManager: dropping persistence after session close | kind=%s",
                record.get("kind", "?"),
            )
            return
        try:
            task = asyncio.create_task(self.persistence(record))
        except Exception:
            logger.exception("ActionFlowManager: failed to schedule persistence (non-fatal)")
            return
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    async def aclose(self, timeout: float = 3.0) -> None:
        """Stop accepting new persistence work and drain in-flight tasks.

        Called from the agent's on_shutdown hook. The 3 s timeout is enough
        at the new 2 s Airtable timeout (§5.1) — anything still pending after
        that is logged and abandoned rather than blocking worker shutdown.
        """
        self._session_closing = True
        if not self._bg_tasks:
            return
        logger.info(
            "ActionFlowManager.aclose | draining %d background task(s)",
            len(self._bg_tasks),
        )
        done, pending = await asyncio.wait(self._bg_tasks, timeout=timeout)
        if pending:
            logger.warning(
                "ActionFlowManager.aclose | %d task(s) still pending after %.1fs — abandoning",
                len(pending), timeout,
            )

    async def handle(self, text: str, flow_kind: Optional[str]) -> str:
        # Start a new flow if none active. The manager passes itself in so
        # flows can fire-and-forget persistence through the shared registry.
        if self.active_flow is None:
            if flow_kind == "booking":
                self.active_flow = BookingFlow(
                    session=self.session, persistence=self.persistence, manager=self,
                )
            elif flow_kind == "cancel":
                self.active_flow = CancellationFlow(
                    session=self.session, persistence=self.persistence, manager=self,
                )
            elif flow_kind == "transfer":
                self.active_flow = TransferFlow(
                    session=self.session, persistence=self.persistence, manager=self,
                )
            else:
                logger.info("ActionFlowManager: no active flow and unknown kind=%r — escalating", flow_kind)
                return FlowResult.ESCALATE

        result = await self.active_flow.handle(text)
        if result in (FlowResult.COMPLETED, FlowResult.ESCALATE):
            self.active_flow = None
        return result

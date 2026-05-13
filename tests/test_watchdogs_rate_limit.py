"""Unit tests for the RateLimitedWatchdog mixin shared by all evaluators."""

from __future__ import annotations

from watchdogs import RateLimitedWatchdog


def test_initial_should_fire_returns_true() -> None:
    w = RateLimitedWatchdog(cooldown_s=10.0)
    assert w.should_fire(now=100.0) is True


def test_should_fire_returns_false_within_cooldown() -> None:
    w = RateLimitedWatchdog(cooldown_s=10.0)
    w.mark_fired(now=100.0)
    assert w.should_fire(now=105.0) is False


def test_should_fire_returns_true_after_cooldown() -> None:
    w = RateLimitedWatchdog(cooldown_s=10.0)
    w.mark_fired(now=100.0)
    assert w.should_fire(now=111.0) is True


def test_mark_fired_increments_count() -> None:
    w = RateLimitedWatchdog(cooldown_s=10.0)
    assert w.shadow_fire_count == 0
    w.mark_fired(now=100.0)
    w.mark_fired(now=200.0)
    assert w.shadow_fire_count == 2


def test_reset_on_state_change_re_arms_immediately() -> None:
    w = RateLimitedWatchdog(cooldown_s=10.0)
    w.mark_fired(now=100.0)
    assert w.should_fire(now=105.0) is False
    w.reset_on_state_change()
    # 5s after the last fire, but reset_on_state_change clears the cooldown
    assert w.should_fire(now=105.0) is True


def test_reset_does_not_reset_count() -> None:
    w = RateLimitedWatchdog(cooldown_s=10.0)
    w.mark_fired(now=100.0)
    w.reset_on_state_change()
    assert w.shadow_fire_count == 1

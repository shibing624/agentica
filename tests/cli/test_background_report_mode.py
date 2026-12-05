# -*- coding: utf-8 -*-
"""
@author: XuMing(xuming624@qq.com)
@description: `background_report_mode: quiet` — every completion still shows, none wakes the agent.

The setting exists because the two halves of a background report have different
costs. Printing a completion block costs nothing and is the reason to watch a
long command at all. Handing it to the idle model buys a turn, and the user then
reads a summary of a report already on screen above it. ``quiet`` keeps the first
and defers the second to the next turn a person starts, so nothing is dropped.
"""
import pytest

from agentica.cli.interactive.app import route_background_report, should_steer_report
from agentica.cli.interactive.session_state import SessionState
from agentica.tools.background_processes import max_report_wakes, report_wake_allowed


class TestSteerDecision:
    def test_an_idle_agent_is_not_woken_in_quiet_mode(self):
        assert should_steer_report(agent_running=False, quiet=True) is False

    def test_a_running_agent_is_steered_even_in_quiet_mode(self):
        """Steering costs no extra turn and lands mid-task, where it is useful."""
        assert should_steer_report(agent_running=True, quiet=True) is True

    def test_the_default_mode_still_hands_the_report_to_an_idle_agent(self):
        assert should_steer_report(agent_running=False, quiet=False) is True
        assert should_steer_report(agent_running=True, quiet=False) is True


class TestHeldReports:
    def test_a_fresh_session_holds_nothing(self):
        assert SessionState().pending_background_reports == []

    def test_held_reports_accumulate_in_arrival_order(self):
        """They ride the next turn in the order they happened, so a later
        completion never reads as if it came first."""
        state = SessionState()
        state.pending_background_reports.append("#1 finished")
        state.pending_background_reports.append("#2 failed")

        assert state.pending_background_reports == ["#1 finished", "#2 failed"]

    def test_held_reports_are_per_session(self):
        """Two sessions in one process must not leak reports into each other."""
        first, second = SessionState(), SessionState()
        first.pending_background_reports.append("#1 finished")

        assert second.pending_background_reports == []


class TestWakeBudget:
    """``background_report_max_wakes`` bounds how many turns reports may open in
    a row on an idle session, so jobs that keep finishing and waking each other
    cannot run unattended forever. Unset means no limit."""

    @staticmethod
    def _setting(monkeypatch, value):
        from agentica.config import profiles

        monkeypatch.setattr(
            profiles, "get_setting",
            lambda key, default=None: value if key == "background_report_max_wakes" else default,
        )

    def test_a_fresh_session_has_spent_nothing(self):
        assert SessionState().background_report_wakes == 0

    def test_no_setting_means_no_limit(self, monkeypatch):
        self._setting(monkeypatch, None)

        assert max_report_wakes() is None
        assert report_wake_allowed(0, None) is True
        assert report_wake_allowed(99, None) is True

    def test_a_whole_number_bounds_the_streak(self, monkeypatch):
        self._setting(monkeypatch, 2)

        assert max_report_wakes() == 2
        assert report_wake_allowed(0, 2) is True
        assert report_wake_allowed(1, 2) is True
        assert report_wake_allowed(2, 2) is False

    @pytest.mark.parametrize("bad", [0, -1, 1.5, "3", True])
    def test_a_bad_value_is_refused_rather_than_read_as_no_limit(self, monkeypatch, bad):
        """A typo must fail loudly at startup, not silently wake forever."""
        self._setting(monkeypatch, bad)

        with pytest.raises(ValueError):
            max_report_wakes()

    def test_routing_spends_wakes_until_cap_then_holds_and_still_steers_when_busy(self):
        state = SessionState()
        handed = []

        def hand(text, *, automated=False):
            handed.append((text, automated))

        # First wake spends budget 0 -> 1.
        route_background_report(state, "r1", quiet=False, max_wakes=1, hand_to_agent=hand)
        # Second on idle session exceeds cap -> held for the next human turn.
        route_background_report(state, "r2", quiet=False, max_wakes=1, hand_to_agent=hand)
        # While busy, steering lands mid-task without burning or needing wake budget.
        state.agent_running = True
        route_background_report(state, "r3", quiet=False, max_wakes=1, hand_to_agent=hand)

        assert handed == [("r1", True), ("r3", True)]
        assert state.background_report_wakes == 1
        assert state.pending_background_reports == ["r2"]

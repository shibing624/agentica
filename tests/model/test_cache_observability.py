# -*- coding: utf-8 -*-
"""P3-1 cache observability: hit ratio, prefix-break attribution, resume warmth."""
import json
import time
from types import SimpleNamespace

import pytest

from agentica.session.log import SessionLog
from agentica.model.message import Message
from agentica.model.usage import RequestUsage, TokenDetails, Usage
from agentica.runner.compress import _prefix_digests, _first_prefix_break, CompressMixin


# ---------------------------------------------------------------------------
# Usage.cache_hit_ratio
# ---------------------------------------------------------------------------

class TestCacheHitRatio:
    def test_openai_inclusive_convention(self):
        # OpenAI: prompt_tokens INCLUDES cached share.
        ru = RequestUsage(input_tokens=1000, input_tokens_details=TokenDetails(cached_tokens=900))
        assert ru.cache_hit_ratio() == pytest.approx(0.9)

    def test_anthropic_exclusive_convention(self):
        # Anthropic: input EXCLUDES cache; true prompt = 100 + 800 + 100.
        ru = RequestUsage(
            input_tokens=100,
            input_tokens_details=TokenDetails(cache_read_tokens=800, cache_creation_tokens=100),
        )
        assert ru.cache_hit_ratio() == pytest.approx(0.8)

    def test_no_cache_data_returns_none_not_zero(self):
        assert RequestUsage(input_tokens=1000).cache_hit_ratio() is None
        ru = RequestUsage(input_tokens=1000, input_tokens_details=TokenDetails())
        assert ru.cache_hit_ratio() is None

    def test_aggregate_usage(self):
        u = Usage()
        u.add(RequestUsage(input_tokens=1000, input_tokens_details=TokenDetails(cached_tokens=900)))
        u.add(RequestUsage(input_tokens=1000, input_tokens_details=TokenDetails(cached_tokens=500)))
        # (900+500) / (fresh 600 + hit 1400) = 0.7
        assert u.cache_hit_ratio() == pytest.approx(0.7)

    def test_aggregate_usage_normalises_each_request_before_merging(self):
        u = Usage()
        # OpenAI-compatible inclusive: prompt includes cached tokens.
        u.add(RequestUsage(
            input_tokens=1000,
            input_tokens_details=TokenDetails(cached_tokens=900, cache_read_tokens=900),
        ))
        # Anthropic exclusive: cache_read is outside input_tokens.
        u.add(RequestUsage(
            input_tokens=100,
            input_tokens_details=TokenDetails(cache_read_tokens=800),
        ))
        assert u.cache_hit_ratio() == pytest.approx((900 + 800) / (1000 + 100 + 800))


# ---------------------------------------------------------------------------
# Prefix digests / break attribution
# ---------------------------------------------------------------------------

def _msgs(*texts):
    return [Message(role=("user" if i % 2 == 0 else "assistant"), content=t) for i, t in enumerate(texts)]


class TestPrefixBreak:
    def test_append_only_tail_is_no_break(self):
        prev = _prefix_digests(_msgs("a", "b"))
        curr = _prefix_digests(_msgs("a", "b", "c"))
        assert _first_prefix_break(prev, curr) is None

    def test_mid_change_reports_index(self):
        prev = _prefix_digests(_msgs("a", "b", "c"))
        curr = _prefix_digests(_msgs("a", "B-CHANGED", "c"))
        assert _first_prefix_break(prev, curr) == 1

    def test_shrink_is_break_at_cut(self):
        prev = _prefix_digests(_msgs("a", "b", "c"))
        curr = _prefix_digests(_msgs("a"))
        assert _first_prefix_break(prev, curr) == 1

    def test_local_fields_do_not_count_as_drift(self):
        m1 = _msgs("a", "b")
        m2 = _msgs("a", "b")
        m2[0].metrics = {"tokens": 999}
        m2[1].provider_data = {"blob": "x"}
        assert _prefix_digests(m1) == _prefix_digests(m2)


class TestEmitContextUsage:
    def _emit(self, prev_usage_ratio, messages, model_extra=None):
        events = []
        agent = SimpleNamespace(
            _event_callback=events.append, name="a", _parent_run_id=None,
            tool_config=SimpleNamespace(compact_token_limit=None),
        )
        usage = Usage()
        if prev_usage_ratio is not None:
            usage.add(RequestUsage(
                input_tokens=1000, input_tokens_details=TokenDetails(cached_tokens=prev_usage_ratio)
            ))
        model = SimpleNamespace(tools=None, context_window=128000, id="gpt-4o", usage=usage,
                                _context_calibration=None)
        if model_extra:
            for k, v in model_extra.items():
                setattr(model, k, v)
        CompressMixin._emit_context_usage(agent, model, messages)
        return events[0], model

    def test_event_carries_ratio_and_break_fields(self):
        event, _ = self._emit(800, _msgs("a"))
        assert event["type"] == "context.usage"
        assert event["cache_hit_ratio"] == pytest.approx(0.8)
        assert event["prefix_break_index"] is None  # first request: nothing to diff

    def test_second_request_reports_break_index(self):
        try:
            ratio = None
            events, agent_msgs = [], _msgs("a", "b")
            agent = SimpleNamespace(
                _event_callback=events.append, name="a", _parent_run_id=None,
                tool_config=SimpleNamespace(compact_token_limit=None),
            )
            model = SimpleNamespace(tools=None, context_window=128000, id="gpt-4o", usage=Usage(),
                                    _context_calibration=None)
            CompressMixin._emit_context_usage(agent, model, agent_msgs)
            changed = _msgs("a", "B-CHANGED")
            CompressMixin._emit_context_usage(agent, model, changed)
        finally:
            pass
        assert events[1]["prefix_break_index"] == 1

    def test_no_usage_no_ratio(self):
        event, _ = self._emit(None, _msgs("a"))
        assert event["cache_hit_ratio"] is None


# ---------------------------------------------------------------------------
# SessionLog.cache_warmth_hint
# ---------------------------------------------------------------------------

class TestCacheWarmthHint:
    def _log(self, tmp_path, with_boundary=True, model="m-a", age_sec=0):
        log = SessionLog("s-warm", base_dir=str(tmp_path))
        log.append("user", "q")
        if with_boundary:
            log.append_compact_boundary("sum", model=model)
        log.append("assistant", "a")
        if age_sec:
            # age every entry by rewriting timestamps into the past
            lines = []
            for line in log.path.read_text(encoding="utf-8").splitlines():
                entry = json.loads(line)
                entry["timestamp"] = time.strftime(
                    "%Y-%m-%dT%H:%M:%S.000Z", time.gmtime(time.time() - age_sec)
                )
                lines.append(json.dumps(entry, ensure_ascii=False))
            log.path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return log

    def test_warm_when_boundary_matches(self, tmp_path):
        log = self._log(tmp_path)
        assert log.cache_warmth_hint("m-a") == "warm"

    def test_cold_on_lineage_mismatch(self, tmp_path):
        log = self._log(tmp_path)
        assert log.cache_warmth_hint("m-b") == "cold"

    def test_unknown_without_boundary(self, tmp_path):
        log = self._log(tmp_path, with_boundary=False)
        assert log.cache_warmth_hint("m-a") == "unknown"

    def test_unknown_without_file(self, tmp_path):
        log = SessionLog("s-nonexistent", base_dir=str(tmp_path))
        assert log.cache_warmth_hint("m-a") == "unknown"

    def test_cold_past_ttl(self, tmp_path):
        log = self._log(tmp_path, age_sec=600)
        assert log.cache_warmth_hint("m-a", ttl_seconds=300) == "cold"

    def test_warm_within_ttl(self, tmp_path):
        log = self._log(tmp_path)
        assert log.cache_warmth_hint("m-a", ttl_seconds=300) == "warm"


class TestCacheCliffPropagation:
    def test_trace_token_usage_surfaces_cache_cliff_and_skips_model_switch(self, tmp_path):
        from agentica.runner.persist import PersistMixin
        from agentica.run.response import RunResponse

        log = SessionLog("s-cliff", base_dir=str(tmp_path))
        events = []
        rr = RunResponse()
        agent = SimpleNamespace(
            model=SimpleNamespace(id="m-a"),
            _session_log=log,
            run_response=rr,
            _parent_run_id=None,
            _event_callback=events.append,
        )
        msgs1 = [
            Message(role="system", content="sys"),
            Message(role="user", content="hello"),
            Message(role="assistant", content="hi", metrics={"prompt_tokens": 2000, "output_tokens": 20}),
        ]
        PersistMixin._trace_token_usage(agent, msgs1)
        assert rr.cache_cliff is False

        # Second request on same model with mutated message #1 and 0 cache_read -> cache_cliff + prefix_intact=False
        msgs2 = [
            Message(role="system", content="sys"),
            Message(role="user", content="MUTATED"),
            Message(role="assistant", content="hi2", metrics={"prompt_tokens": 2200, "output_tokens": 20}),
        ]
        PersistMixin._trace_token_usage(agent, msgs2)
        assert rr.cache_cliff is True
        assert rr.prefix_intact is False
        assert rr.prefix_diverged_at == 1
        assert any(e.get("type") == "cache.cliff" and e.get("prefix_intact") is False for e in events)

        # Model switch on next turn resets baseline so no false cliff is fired
        rr2 = RunResponse()
        agent.run_response = rr2
        agent.model = SimpleNamespace(id="m-b")
        events.clear()
        PersistMixin._trace_token_usage(agent, msgs2)
        assert rr2.cache_cliff is False
        assert events == []


class TestShrinkingPromptIsNotACliff:
    def test_a_smaller_prompt_served_from_cache_reports_no_cliff(self, tmp_path):
        from agentica.runner.persist import PersistMixin
        from agentica.run.response import RunResponse

        log = SessionLog("s-shrink", base_dir=str(tmp_path))
        events = []
        rr = RunResponse()
        agent = SimpleNamespace(
            model=SimpleNamespace(id="m-a"),
            _session_log=log,
            run_response=rr,
            _parent_run_id=None,
            _event_callback=events.append,
        )
        first = [
            Message(role="system", content="sys"),
            Message(role="user", content="hello"),
            Message(role="assistant", content="hi", metrics={
                "prompt_tokens": 4000, "output_tokens": 20,
                "prompt_tokens_details": {"cached_tokens": 0},
            }),
        ]
        PersistMixin._trace_token_usage(agent, first)
        assert rr.cache_cliff is False

        # The prompt shrank (trimmed tool results) and 95% of what is left still
        # came from cache: nothing was lost, so this must not fire a cliff.
        second = [
            Message(role="system", content="sys"),
            Message(role="user", content="hello"),
            Message(role="assistant", content="hi2", metrics={
                "prompt_tokens": 2800, "output_tokens": 20,
                "prompt_tokens_details": {"cached_tokens": 2660},
            }),
        ]
        PersistMixin._trace_token_usage(agent, second)
        assert rr.cache_cliff is False
        assert rr.prefix_reuse_ratio == round(2660 / 2800, 4)
        assert events == []


class TestCacheCliffHiddenBugs:
    def test_reuse_ratio_clamped_to_one_when_cache_read_exceeds_prev_prompt(self, tmp_path):
        from agentica.runner.persist import PersistMixin
        from agentica.run.response import RunResponse

        log = SessionLog("s-clamp", base_dir=str(tmp_path))
        rr = RunResponse()
        agent = SimpleNamespace(
            model=SimpleNamespace(id="m-a"),
            _session_log=log,
            run_response=rr,
            _parent_run_id=None,
            _event_callback=None,
        )
        PersistMixin._trace_token_usage(agent, [
            Message(role="assistant", content="a1", metrics={"prompt_tokens": 148730, "output_tokens": 20}),
        ])
        PersistMixin._trace_token_usage(agent, [
            Message(role="assistant", content="a2", metrics={
                "prompt_tokens": 150199,
                "output_tokens": 20,
                "prompt_tokens_details": {"cached_tokens": 148904},
            }),
        ])
        assert rr.prefix_reuse_ratio == 1.0
        assert rr.cache_cliff is False

    def test_fallback_active_model_resets_baseline(self, tmp_path):
        from agentica.runner.persist import PersistMixin
        from agentica.run.response import RunResponse

        log = SessionLog("s-fallback", base_dir=str(tmp_path))
        events = []
        rr = RunResponse()
        primary = SimpleNamespace(id="m-primary")
        fallback = SimpleNamespace(id="m-fallback")
        agent = SimpleNamespace(
            model=primary,
            _session_log=log,
            run_response=rr,
            _parent_run_id=None,
            _event_callback=events.append,
        )
        PersistMixin._trace_token_usage(agent, [
            Message(role="assistant", content="a1", metrics={"prompt_tokens": 5000, "output_tokens": 20}),
        ], active_model=primary)
        PersistMixin._trace_token_usage(agent, [
            Message(role="assistant", content="a2", metrics={
                "prompt_tokens": 5200,
                "output_tokens": 20,
                "prompt_tokens_details": {"cached_tokens": 0},
            }),
        ], active_model=fallback)
        assert rr.cache_cliff is False
        assert events == []
        assert log._last_request_model_id == "m-fallback"

    def test_trace_recomputes_stale_shrunken_cliff_and_clamps_ratio(self, tmp_path):
        from agentica.session.trace import analyze_entries

        log = SessionLog("s-stale-trace", base_dir=str(tmp_path))
        log.append_event("request_begin")
        log.append_event("token_usage", request={
            "input": 4000, "cache_read": 0, "cache_write": 0, "output": 20, "total": 4020,
        })
        log.append_event("request_end", status="completed")
        # Legacy entry recorded before 7c1b3931: shrunken prompt flagged as cliff.
        log.append_event("request_begin")
        log.append_event("token_usage", request={
            "input": 140, "cache_read": 2660, "cache_write": 0, "output": 20, "total": 2820,
            "prev_prompt": 4000, "prefix_reuse_ratio": 0.665, "cache_cliff": True,
        })
        log.append_event("request_end", status="completed")
        # Legacy entry with ratio > 1.0.
        log.append_event("request_begin")
        log.append_event("token_usage", request={
            "input": 100, "cache_read": 2850, "cache_write": 0, "output": 20, "total": 2970,
            "prev_prompt": 2800, "prefix_reuse_ratio": 1.0179,
        })
        log.append_event("request_end", status="completed")

        analysis = analyze_entries(log.iter_raw_entries())
        assert analysis["totals"]["cacheCliffs"] == 0
        reqs = analysis["requests"]
        assert reqs[1]["prefixReuseRatio"] == 0.95
        assert not reqs[1].get("cacheCliff")
        assert reqs[2]["prefixReuseRatio"] == 1.0

    def test_read_active_prelude_skips_baseline_without_model_and_seeds_model_when_known(self, tmp_path):
        log_no_model = SessionLog("s-no-model", base_dir=str(tmp_path))
        log_no_model.append_event("token_usage", request={
            "input": 5000, "cache_read": 0, "cache_write": 0, "output": 10, "total": 5010,
        })
        log_no_model.load_active_prelude(model="m-a")
        assert log_no_model._last_request_prompt_tokens == 0
        assert log_no_model._last_request_model_id is None

        log_with_model = SessionLog("s-with-model", base_dir=str(tmp_path))
        log_with_model.append_event("session_meta", model="m-a")
        log_with_model.append_event("token_usage", request={
            "input": 5000, "cache_read": 0, "cache_write": 0, "output": 10, "total": 5010,
        })
        log_with_model.load_active_prelude(model="m-a")
        assert log_with_model._last_request_prompt_tokens == 5000
        assert log_with_model._last_request_model_id == "m-a"

    def test_trace_does_not_flag_cliff_after_model_switch_or_fallback(self, tmp_path):
        from agentica.session.trace import analyze_entries

        log = SessionLog("s-switch-cliff", base_dir=str(tmp_path))
        log.append_event("session_meta", model="m-a")
        log.append_event("request_begin")
        log.append_event("token_usage", request={
            "input": 5000, "cache_read": 0, "cache_write": 0, "output": 20, "total": 5020,
            "model": "m-a",
        })
        log.append_event("request_end", status="completed")

        # Explicit /model switch to m-b: persist omits prev_prompt; trace must not
        # compare against m-a's prev_window_prompt.
        log.append_event("model_switch", **{"from": {"model": "m-a"}, "to": {"model": "m-b"}})
        log.append_event("request_begin")
        log.append_event("token_usage", request={
            "input": 5200, "cache_read": 0, "cache_write": 0, "output": 20, "total": 5220,
            "model": "m-b",
        })
        log.append_event("request_end", status="completed")

        # In-turn fallback (new format with request.model): m-b -> m-c without model_switch.
        log.append_event("request_begin")
        log.append_event("token_usage", request={
            "input": 5300, "cache_read": 0, "cache_write": 0, "output": 20, "total": 5320,
            "model": "m-c",
        })
        log.append_event("request_end", status="completed", model="m-c")

        # Legacy fallback log: token_usage has no model, only request_end records m-d.
        log.append_event("request_begin")
        log.append_event("token_usage", request={
            "input": 5400, "cache_read": 0, "cache_write": 0, "output": 20, "total": 5420,
        })
        log.append_event("request_end", status="completed", model="m-d")

        # Real cache cliff on the same model (m-d -> m-d) is still detected.
        log.append_event("request_begin")
        log.append_event("token_usage", request={
            "input": 5500, "cache_read": 0, "cache_write": 0, "output": 20, "total": 5520,
            "model": "m-d",
        })
        log.append_event("request_end", status="completed", model="m-d")

        analysis = analyze_entries(log.iter_raw_entries())
        reqs = analysis["requests"]
        assert len(reqs) == 5
        assert not reqs[1].get("cacheCliff")
        assert "prefixReuseRatio" not in reqs[1]
        assert not reqs[2].get("cacheCliff")
        assert "prefixReuseRatio" not in reqs[2]
        assert not reqs[3].get("cacheCliff")
        assert "prefixReuseRatio" not in reqs[3]
        assert reqs[4].get("cacheCliff") is True
        assert analysis["totals"]["cacheCliffs"] == 1

    def test_active_prelude_tracks_fallback_and_model_switch_baseline_model(self, tmp_path):
        log = SessionLog("s-prelude-fallback", base_dir=str(tmp_path))
        log.append_event("session_meta", model="m-primary")
        log.append_event("request_begin")
        log.append_event("token_usage", request={
            "input": 4000, "cache_read": 0, "cache_write": 0, "output": 10, "total": 4010,
        })
        log.append_event("request_end", status="completed", model="m-fallback")

        # Resuming on m-primary should seed _last_request_model_id with m-fallback
        # so the first request back on m-primary resets the baseline cleanly.
        log.load_active_prelude(model="m-primary")
        assert log._last_request_prompt_tokens == 4000
        assert log._last_request_model_id == "m-fallback"

        log2 = SessionLog("s-prelude-switch", base_dir=str(tmp_path))
        log2.append_event("session_meta", model="m-a")
        log2.append_event("token_usage", request={
            "input": 4000, "cache_read": 0, "cache_write": 0, "output": 10, "total": 4010,
        })
        log2.append_event("model_switch", **{"from": {"model": "m-a"}, "to": {"model": "m-b"}})
        log2.load_active_prelude(model="m-b")
        assert log2._last_request_prompt_tokens == 0
        assert log2._last_request_model_id is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

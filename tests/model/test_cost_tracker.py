# -*- coding: utf-8 -*-
"""Tests for agentica.model.cost — per-run LLM cost accounting."""
import json
import os
import tempfile
import unittest

from agentica.model.cost import (
    _CACHE_SCHEMA_VERSION,
    _CACHE_TTL,
    _FALLBACK_PRICING,
    _get_catalog,
    _get_model_entry,
    _load_cached,
    _parse_catalog,
    CostTracker,
    get_model_context_window,
    get_model_supports_images,
    ModelUsageStat,
    _REFRESH_RETRY_BACKOFFS,
    _refresh_cooldown_seconds,
    refresh_model_catalog,
    refresh_model_catalog_if_stale_in_background,
    refresh_model_catalog_in_background,
)


class TestCostTrackerNormalise(unittest.TestCase):
    """_normalise strips provider prefixes and lowercases."""

    def test_openai_prefix(self):
        self.assertEqual(CostTracker._normalise("openai/gpt-4o"), "gpt-4o")

    def test_anthropic_prefix(self):
        self.assertEqual(CostTracker._normalise("anthropic/claude-3-haiku"), "claude-3-haiku")

    def test_groq_prefix(self):
        self.assertEqual(CostTracker._normalise("groq/llama3-70b-8192"), "llama3-70b-8192")

    def test_together_ai_prefix(self):
        self.assertEqual(CostTracker._normalise("together_ai/mixtral"), "mixtral")

    def test_no_prefix(self):
        self.assertEqual(CostTracker._normalise("gpt-4o-mini"), "gpt-4o-mini")

    def test_uppercase_lowered(self):
        self.assertEqual(CostTracker._normalise("GPT-4O"), "gpt-4o")

    def test_whitespace_stripped(self):
        self.assertEqual(CostTracker._normalise("  gpt-4o  "), "gpt-4o")


class TestCostTrackerLookupPricing(unittest.TestCase):
    """_lookup_pricing: exact match → prefix match → family match → zero."""

    def test_exact_match(self):
        ct = CostTracker()
        pricing = ct._lookup_pricing("gpt-4o-mini")
        self.assertGreater(pricing["input"], 0)
        self.assertGreater(pricing["output"], 0)

    def test_prefix_match(self):
        ct = CostTracker()
        pricing = ct._lookup_pricing("gpt-4o-2024-11-20")
        self.assertGreater(pricing["input"], 0)
        self.assertGreater(pricing["output"], 0)

    def test_dated_snapshot_uses_longest_prefix(self):
        ct = CostTracker()
        # A pinned snapshot must bill as its own model, not as the parent:
        # "gpt-4o-mini-2024-07-18" → "gpt-4o-mini", never "gpt-4o".
        for dated, base in (
            ("gpt-4o-mini-2024-07-18", "gpt-4o-mini"),
            ("gpt-4.1-nano-2025-04-14", "gpt-4.1-nano"),
            ("gpt-5-mini-2025-08-07", "gpt-5-mini"),
            ("o3-mini-2025-01-31", "o3-mini"),
        ):
            self.assertEqual(ct._lookup_pricing(dated), ct._lookup_pricing(base), dated)

    def test_prefix_match_agrees_with_model_entry(self):
        ct = CostTracker()
        # Pricing and context_window must resolve to the same catalog entry.
        pricing = ct._lookup_pricing("gpt-4o-mini-2024-07-18")
        self.assertEqual(pricing, _get_model_entry("gpt-4o-mini-2024-07-18"))

    def test_family_match(self):
        ct = CostTracker()
        # "claude-unknown-version" → family "claude" matches "claude-opus-4"
        pricing = ct._lookup_pricing("claude-unknown-version")
        self.assertIn("input", pricing)
        self.assertGreater(pricing["input"], 0)

    def test_unknown_model_returns_zero(self):
        ct = CostTracker()
        pricing = ct._lookup_pricing("totally-unknown-model-xyz")
        self.assertEqual(pricing["input"], 0.0)
        self.assertEqual(pricing["output"], 0.0)
        self.assertTrue(ct.has_unknown_model)


class TestCostTrackerRecord(unittest.TestCase):
    """record() calculates cost and accumulates stats."""

    def test_record_returns_cost(self):
        ct = CostTracker()
        cost = ct.record("gpt-4o-mini", input_tokens=1000, output_tokens=500)
        # gpt-4o-mini: input 0.15/M, output 0.60/M
        expected = 1000 * 0.15 / 1_000_000 + 500 * 0.60 / 1_000_000
        self.assertAlmostEqual(cost, expected, places=8)

    def test_record_accumulates_totals(self):
        ct = CostTracker()
        ct.record("gpt-4o-mini", input_tokens=100, output_tokens=50)
        ct.record("gpt-4o-mini", input_tokens=200, output_tokens=100)
        self.assertEqual(ct.total_input_tokens, 300)
        self.assertEqual(ct.total_output_tokens, 150)
        self.assertEqual(ct.turns, 2)
        self.assertGreater(ct.total_cost_usd, 0)

    def test_record_with_cache_tokens(self):
        ct = CostTracker()
        cost = ct.record("gpt-4o", input_tokens=100, output_tokens=50,
                         cache_read_tokens=200, cache_write_tokens=50)
        self.assertGreater(cost, 0)
        stat = ct.model_usage["gpt-4o"]
        self.assertEqual(stat.cache_read_tokens, 200)
        self.assertEqual(stat.cache_write_tokens, 50)

    def test_record_per_model_breakdown(self):
        ct = CostTracker()
        ct.record("gpt-4o-mini", input_tokens=100, output_tokens=50)
        ct.record("gpt-4o", input_tokens=100, output_tokens=50)
        self.assertIn("gpt-4o-mini", ct.model_usage)
        self.assertIn("gpt-4o", ct.model_usage)
        self.assertEqual(ct.model_usage["gpt-4o-mini"].requests, 1)
        self.assertEqual(ct.model_usage["gpt-4o"].requests, 1)

    def test_record_unknown_model(self):
        ct = CostTracker()
        cost = ct.record("unknown-model", input_tokens=1000, output_tokens=500)
        self.assertEqual(cost, 0.0)
        self.assertTrue(ct.has_unknown_model)


class TestCostTrackerPromptTotals(unittest.TestCase):
    """total_prompt_tokens is the figure anything showing "tokens used" wants.

    total_input_tokens counts only freshly billed input, so on a cache-pricing
    provider it omits the whole cached prefix.
    """

    def test_counts_cached_prefix(self):
        ct = CostTracker()
        ct.record("claude-3-5-sonnet", input_tokens=1000, output_tokens=50,
                  cache_read_tokens=80000, cache_write_tokens=1500)
        self.assertEqual(ct.total_input_tokens, 1000)
        self.assertEqual(ct.total_cache_read_tokens, 80000)
        self.assertEqual(ct.total_cache_write_tokens, 1500)
        self.assertEqual(ct.total_prompt_tokens, 82500)

    def test_sums_across_calls_and_models(self):
        ct = CostTracker()
        ct.record("gpt-4o", input_tokens=500, output_tokens=10)
        ct.record("claude-3-5-sonnet", input_tokens=200, output_tokens=10,
                  cache_read_tokens=9000)
        self.assertEqual(ct.total_prompt_tokens, 9700)

    def test_matches_input_total_without_caching(self):
        ct = CostTracker()
        ct.record("gpt-4o", input_tokens=1000, output_tokens=100)
        ct.record("gpt-4o", input_tokens=2000, output_tokens=100)
        self.assertEqual(ct.total_prompt_tokens, ct.total_input_tokens)


class TestCostTrackerSummary(unittest.TestCase):
    """summary() generates human-readable output."""

    def test_summary_format(self):
        ct = CostTracker()
        ct.record("gpt-4o-mini", input_tokens=1000, output_tokens=500)
        s = ct.summary()
        self.assertIn("Total cost:", s)
        self.assertIn("Total tokens:", s)
        self.assertIn("API calls:", s)
        self.assertIn("gpt-4o-mini", s)

    def test_summary_unknown_model_warning(self):
        ct = CostTracker()
        ct.record("unknown-xyz", input_tokens=100, output_tokens=50)
        s = ct.summary()
        self.assertIn("unknown model", s)

    def test_summary_empty(self):
        ct = CostTracker()
        s = ct.summary()
        self.assertIn("$0.0000", s)


class TestModelUsageStat(unittest.TestCase):
    """ModelUsageStat defaults."""

    def test_defaults(self):
        stat = ModelUsageStat()
        self.assertEqual(stat.input_tokens, 0)
        self.assertEqual(stat.output_tokens, 0)
        self.assertEqual(stat.cost_usd, 0.0)
        self.assertEqual(stat.requests, 0)


class TestPricingCache(unittest.TestCase):
    """Cache load/save via file mtime TTL."""

    def test_remote_catalog_overrides_fallback(self):
        remote = {
            "gpt-4o": {
                "input": 99.0,
                "output": 199.0,
                "cache_read": 9.0,
                "cache_write": 0.0,
                "context_window": 999999,
                "input_modalities": ("text",),
            }
        }
        with (
            unittest.mock.patch("agentica.model.cost._MODEL_CATALOG", None),
            unittest.mock.patch("agentica.model.cost._load_cached", return_value=remote),
        ):
            catalog = _get_catalog()

        self.assertEqual(catalog["gpt-4o"], remote["gpt-4o"])
        self.assertIn("gpt-5", catalog)

    def test_catalog_lookup_does_not_fetch_network_on_cache_miss(self):
        with (
            unittest.mock.patch("agentica.model.cost._MODEL_CATALOG", None),
            unittest.mock.patch("agentica.model.cost._load_cached", return_value=None),
            unittest.mock.patch("agentica.model.cost._fetch_and_cache", side_effect=AssertionError("network fetch")),
        ):
            catalog = _get_catalog()

        self.assertEqual(catalog["gpt-4o"]["context_window"], 128000)

    def test_catalog_lookup_uses_stale_cache_without_fetching(self):
        stale = {
            "stale-only-model": {
                "input": 0.1,
                "output": 0.2,
                "cache_read": 0.0,
                "cache_write": 0.0,
                "context_window": 123456,
                "input_modalities": ("text",),
            }
        }

        def _fake_load_cached(ignore_ttl: bool = False):
            return stale if ignore_ttl else None

        with (
            unittest.mock.patch("agentica.model.cost._MODEL_CATALOG", None),
            unittest.mock.patch("agentica.model.cost._load_cached", side_effect=_fake_load_cached),
            unittest.mock.patch("agentica.model.cost._fetch_and_cache", side_effect=AssertionError("network fetch")),
        ):
            catalog = _get_catalog()

        self.assertEqual(catalog["stale-only-model"]["context_window"], 123456)

    def test_background_refresh_starts_once_as_daemon(self):
        thread = unittest.mock.Mock()
        with (
            unittest.mock.patch("agentica.model.cost._CATALOG_REFRESH_STARTED", False),
            unittest.mock.patch("agentica.model.cost._CATALOG_REFRESH_INFLIGHT", False),
            unittest.mock.patch("agentica.model.cost.threading.Thread", return_value=thread) as thread_class,
        ):
            self.assertTrue(refresh_model_catalog_in_background())
            self.assertFalse(refresh_model_catalog_in_background())

        thread_class.assert_called_once_with(
            target=unittest.mock.ANY,
            daemon=True,
            name="agentica-model-catalog-refresh",
        )
        thread.start.assert_called_once_with()

    def test_all_fallback_entries_declare_input_modalities(self):
        self.assertTrue(
            all(entry.get("input_modalities") for entry in _FALLBACK_PRICING.values())
        )
        self.assertIn("image", _FALLBACK_PRICING["claude-haiku-3-5"]["input_modalities"])
        self.assertIn("image", _FALLBACK_PRICING["gemini-1.5-pro"]["input_modalities"])

    def test_cache_round_trip(self):
        """Write cache, load it back — pricing should match."""

        pricing = {
            "gpt-test": {
                "input": 1.0,
                "output": 2.0,
                "cache_read": 0.0,
                "cache_write": 0.0,
                "input_modalities": ("text", "image"),
            }
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = os.path.join(tmpdir, "model_pricing_cache.json")
            with unittest.mock.patch("agentica.model.cost._get_cache_path", return_value=cache_path):
                with open(cache_path, "w") as f:
                    json.dump(
                        {"schema_version": _CACHE_SCHEMA_VERSION, "models": pricing},
                        f,
                    )

                loaded = _load_cached()
                self.assertIsNotNone(loaded)
                self.assertIn("gpt-test", loaded)
                self.assertEqual(loaded["gpt-test"]["input"], 1.0)
                self.assertEqual(loaded["gpt-test"]["input_modalities"], ("text", "image"))

    def test_old_cache_schema_returns_none(self):

        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = os.path.join(tmpdir, "model_pricing_cache.json")
            with open(cache_path, "w") as f:
                json.dump({"gpt-test": {"input": 1.0}}, f)

            with unittest.mock.patch("agentica.model.cost._get_cache_path", return_value=cache_path):
                self.assertIsNone(_load_cached())

    def test_cache_expired_returns_none(self):
        """Stale cache (mtime older than TTL) should return None."""

        pricing = {"gpt-stale": {"input": 1.0, "output": 2.0, "cache_read": 0.0, "cache_write": 0.0}}

        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = os.path.join(tmpdir, "model_pricing_cache.json")
            with open(cache_path, "w") as f:
                json.dump(pricing, f)

            stale_time = os.path.getmtime(cache_path) - _CACHE_TTL - 100
            os.utime(cache_path, (stale_time, stale_time))

            with unittest.mock.patch("agentica.model.cost._get_cache_path", return_value=cache_path):
                loaded = _load_cached()
                self.assertIsNone(loaded)

    def test_missing_cache_returns_none(self):
        """Non-existent cache file should return None."""
        with unittest.mock.patch("agentica.model.cost._get_cache_path", return_value="/nonexistent/path.json"):
            self.assertIsNone(_load_cached())

    def test_parse_catalog_extracts_pricing(self):
        """_parse_catalog should convert models.dev format to flat pricing dict."""

        catalog = {
            "openai": {
                "models": {
                    "gpt-test-model": {
                        "cost": {"input": 5.0, "output": 15.0, "cache_read": 0.5},
                        "limit": {"context": 128000},
                        "modalities": {"input": ["text", "image"], "output": ["text"]},
                    }
                }
            }
        }
        result = _parse_catalog(catalog)
        self.assertIn("gpt-test-model", result)
        self.assertEqual(result["gpt-test-model"]["input"], 5.0)
        self.assertEqual(result["gpt-test-model"]["output"], 15.0)
        self.assertEqual(result["gpt-test-model"]["cache_read"], 0.5)
        self.assertEqual(result["gpt-test-model"]["cache_write"], 0.0)
        self.assertEqual(result["gpt-test-model"]["context_window"], 128000)
        self.assertEqual(result["gpt-test-model"]["input_modalities"], ("text", "image"))

    def test_parse_catalog_official_provider_takes_priority(self):
        """Official provider (openai) should override third-party (302ai)."""

        catalog = {
            "302ai": {
                "models": {
                    "gpt-4o": {
                        "cost": {"input": 2.50, "output": 10.00, "cache_read": 0.0},
                        "limit": {"context": 64000},
                    }
                }
            },
            "openai": {
                "models": {
                    "gpt-4o": {
                        "cost": {"input": 2.50, "output": 10.00, "cache_read": 1.25},
                        "limit": {"context": 128000},
                    }
                }
            },
        }
        result = _parse_catalog(catalog)
        self.assertEqual(result["gpt-4o"]["cache_read"], 1.25)
        self.assertEqual(result["gpt-4o"]["context_window"], 128000)

    def test_parse_catalog_third_party_does_not_override_official(self):
        """Once official is recorded, third-party entries are ignored."""

        catalog = {
            "openai": {
                "models": {
                    "gpt-4o": {
                        "cost": {"input": 2.50, "output": 10.00, "cache_read": 1.25},
                        "limit": {"context": 128000},
                    }
                }
            },
            "some-reseller": {
                "models": {
                    "gpt-4o": {
                        "cost": {"input": 5.00, "output": 20.00, "cache_read": 0.0},
                        "limit": {"context": 32000},
                    }
                }
            },
        }
        result = _parse_catalog(catalog)
        self.assertEqual(result["gpt-4o"]["cache_read"], 1.25)
        self.assertEqual(result["gpt-4o"]["context_window"], 128000)


class TestGetModelContextWindow(unittest.TestCase):
    """get_model_context_window: catalog lookup for context limits."""

    def test_exact_match_from_fallback(self):
        cw = get_model_context_window("gpt-4o")
        self.assertEqual(cw, 128000)

    def test_exact_match_glm5(self):
        cw = get_model_context_window("glm-5")
        self.assertEqual(cw, 204800)

    def test_prefix_match(self):
        cw = get_model_context_window("gpt-4o-2024-11-20")
        self.assertGreater(cw, 0)

    def test_unknown_returns_default(self):
        cw = get_model_context_window("totally-unknown-xyz", default=32000)
        self.assertEqual(cw, 32000)

    def test_unknown_model_uses_300k_in_lookup_and_chat_models(self):
        from agentica.model.anthropic.claude import Claude
        from agentica.model.ollama.chat import Ollama
        from agentica.model.openai.chat import OpenAIChat
        from agentica.model.openai.responses import OpenAIResponses

        model_id = "unlisted-context-window-fixture"
        with unittest.mock.patch("agentica.model.cost._MODEL_CATALOG", {}):
            self.assertEqual(get_model_context_window(model_id), 300_000)
            for model_cls in (OpenAIChat, OpenAIResponses, Claude, Ollama):
                with self.subTest(model=model_cls.__name__):
                    self.assertEqual(model_cls(id=model_id).context_window, 300_000)

    def test_explicit_window_wins_over_catalog_even_at_fallback_size(self):
        from agentica.model.openai.responses import OpenAIResponses

        catalog = {"context-window-fixture": {"context_window": 1_050_000}}
        with unittest.mock.patch("agentica.model.cost._MODEL_CATALOG", catalog):
            self.assertEqual(OpenAIResponses(id="context-window-fixture").context_window, 1_050_000)
            for size in (200_000, 300_000):
                with self.subTest(context_window=size):
                    model = OpenAIResponses(id="context-window-fixture", context_window=size)
                    self.assertEqual(model.context_window, size)

    def test_qwen_max_context(self):
        cw = get_model_context_window("qwen-max")
        self.assertEqual(cw, 32768)


class TestGetModelSupportsImages(unittest.TestCase):
    """get_model_supports_images: catalog lookup for image input support."""

    def test_fallback_vision_model(self):

        self.assertTrue(get_model_supports_images("openai/gpt-4o"))

    def test_dated_model_uses_longest_prefix(self):

        self.assertTrue(get_model_supports_images("gpt-4o-2024-11-20"))

    def test_text_only_and_unknown_models(self):

        self.assertFalse(get_model_supports_images("gpt-4"))
        self.assertFalse(get_model_supports_images("unknown-company-model"))

    def test_deepseek_models_support_images_in_fallback_catalog(self):
        with unittest.mock.patch("agentica.model.cost._MODEL_CATALOG", None):
            for model_id in ("deepseek-v4-flash", "deepseek-v4-pro", "deepseek-chat", "deepseek-reasoner"):
                self.assertTrue(get_model_supports_images(model_id), model_id)

    def test_dot_and_hyphen_model_version_aliases(self):
        catalog = {
            "gpt-6-3-astra": {
                "input": 8.0,
                "output": 40.0,
                "cache_read": 0.4,
                "cache_write": 10.0,
                "context_window": 1_050_000,
                "input_modalities": ("text", "image", "pdf"),
            },
            "claude-opus-5.5": {
                "input": 5.0,
                "output": 25.0,
                "cache_read": 0.5,
                "cache_write": 6.25,
                "context_window": 1_000_000,
                "input_modalities": ("text", "image"),
            },
        }
        with unittest.mock.patch("agentica.model.cost._MODEL_CATALOG", catalog):
            self.assertEqual(get_model_context_window("gpt-6.3-astra"), 1_050_000)
            self.assertTrue(get_model_supports_images("gpt-6.3-astra"))
            self.assertEqual(get_model_context_window("claude-opus-5-5"), 1_000_000)
            self.assertTrue(get_model_supports_images("claude-opus-5-5"))

    def test_refresh_if_stale_skips_fresh_cache_and_refreshes_expired(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = os.path.join(tmpdir, "model_pricing_cache.json")
            with open(cache_path, "w") as f:
                json.dump({"schema_version": _CACHE_SCHEMA_VERSION, "models": {}}, f)
            with (
                unittest.mock.patch("agentica.model.cost._get_cache_path", return_value=cache_path),
                unittest.mock.patch("agentica.model.cost.refresh_model_catalog_in_background", return_value=True) as refresh_bg,
            ):
                self.assertFalse(refresh_model_catalog_if_stale_in_background())
                refresh_bg.assert_not_called()

                stale_time = os.path.getmtime(cache_path) - _CACHE_TTL - 100
                os.utime(cache_path, (stale_time, stale_time))
                self.assertTrue(refresh_model_catalog_if_stale_in_background())
                refresh_bg.assert_called_once_with()

    def test_failed_refresh_backs_off_and_stops_retrying_when_unreachable(self):
        import httpx

        self.assertEqual(_refresh_cooldown_seconds(True, 0), float(_CACHE_TTL))
        self.assertEqual(_refresh_cooldown_seconds(False, 1), 300.0)
        self.assertEqual(_refresh_cooldown_seconds(False, 2), 900.0)
        self.assertEqual(_refresh_cooldown_seconds(False, 3), 3600.0)
        self.assertEqual(_refresh_cooldown_seconds(False, 4), float(_CACHE_TTL))

        req = httpx.Request("GET", "https://models.dev/api.json")
        not_found = httpx.HTTPStatusError(
            "404", request=req, response=httpx.Response(404, request=req)
        )
        with (
            unittest.mock.patch("agentica.model.cost._MODEL_CATALOG", None),
            unittest.mock.patch("agentica.model.cost._CATALOG_CONSECUTIVE_FAILURES", 0),
            unittest.mock.patch("agentica.model.cost._CATALOG_LAST_SUCCEEDED", False),
            unittest.mock.patch("agentica.model.cost._load_cached", return_value=None),
            unittest.mock.patch("agentica.model.cost.httpx.get", side_effect=not_found),
        ):
            import agentica.model.cost as cost_mod
            refresh_model_catalog()
            # Permanent 4xx skips short-interval retries and cools down for full TTL.
            self.assertGreater(cost_mod._CATALOG_CONSECUTIVE_FAILURES, len(_REFRESH_RETRY_BACKOFFS))
            self.assertEqual(
                _refresh_cooldown_seconds(cost_mod._CATALOG_LAST_SUCCEEDED, cost_mod._CATALOG_CONSECUTIVE_FAILURES),
                float(_CACHE_TTL),
            )


if __name__ == "__main__":
    unittest.main()

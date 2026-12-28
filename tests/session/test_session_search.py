# -*- coding: utf-8 -*-
import os
import tempfile
import unittest

os.environ.setdefault("OPENAI_API_KEY", "fake_openai_key")

from agentica.compression.token_budget import WINDOW_CONTINUATION_MARK
from agentica.session.rows import strip_window_preamble
from agentica.session.log import SessionLog
from agentica.session.search import (
    USER_QUESTION_BUDGET_CHARS,
    list_user_questions,
    search_terms,
)


class TestSearchTerms(unittest.TestCase):
    def test_chinese_bigrams(self):
        terms = search_terms("工单号")
        self.assertIn("工单", terms)
        self.assertIn("单号", terms)
        self.assertIn("工单号", terms)

    def test_drops_stopwords(self):
        terms = search_terms("what dump 什么 ZX-41827")
        self.assertIn("zx-41827", terms)
        self.assertNotIn("what", terms)
        self.assertNotIn("dump", terms)


class TestSearchEntriesRank(unittest.TestCase):
    def test_gongdanhao_hits_ticket(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = SessionLog("s", base_dir=tmp)
            for i in range(12):
                log.append("user", f"[pad {i:04d}] Unrelated monsoon dump Kalmora")
            log.append("user", "工单 ZX-41827 是这次唯一的追踪号")
            hits = log.search_entries("工单号", limit=5)
        self.assertTrue(hits)
        self.assertIn("ZX-41827", hits[0]["snippet"])

    def test_later_decision_outranks_earlier_same_score_tie_break(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = SessionLog("s", base_dir=tmp)
            log.append("user", "缓存用 Redis")
            for i in range(8):
                log.append("user", f"[pad {i:04d}] Unrelated monsoon")
            log.append("user", "改口：缓存改用 KeyDB，不要再用 Redis")
            hits = log.search_entries("KeyDB 缓存", limit=5)
        self.assertTrue(hits)
        self.assertIn("KeyDB", hits[0]["snippet"])

    def test_token_budget_phrase_still_works(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = SessionLog("s", base_dir=tmp)
            log.append("user", "we decided the token budget is 300k")
            hits = log.search_entries("token budget")
        self.assertTrue(hits)
        self.assertIn("300k", hits[0]["snippet"])

    def _compacted_log(self, tmp: str) -> SessionLog:
        log = SessionLog("s", base_dir=tmp)
        log.append(
            "user",
            "所以现在敲、compact就是写note.md文件吗？ 本质也是llm summary吧，"
            "我没特别get到比之前强很大吗?",
        )
        log.append("assistant", "/compact is an empty-window cut, not a note write.")
        log.append("user", "那当前的note.md在哪里？")
        log.append("assistant", "notes_path_for next to the jsonl.")
        log.append_compact_boundary("", window_id=1)
        log.append(
            "user",
            "<context_window>\nCurrent context window 1.\n"
            "You have 512000 tokens left in this context window.\n"
            "</context_window>\n\n",
        )
        log.append("user", "h")
        log.append("user", "hi")
        log.append("user", "前面问了啥")
        return log

    def test_empty_query_is_not_a_keyword_search(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = self._compacted_log(tmp)
            self.assertEqual(log.search_entries("", limit=8), [])

    def test_list_user_questions_newest_first_skips_preamble(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = self._compacted_log(tmp)
            hits = log.list_user_questions(limit=8)
        texts = [h["snippet"] for h in hits]
        self.assertTrue(all(h["type"] == "user" for h in hits))
        self.assertIn("前面问了啥", texts)
        self.assertIn("那当前的note.md在哪里？", texts)
        self.assertTrue(any("compact就是写note.md" in t for t in texts))
        self.assertFalse(any("<context_window>" in t for t in texts))
        self.assertLess(texts.index("前面问了啥"), texts.index("那当前的note.md在哪里？"))

    def test_list_user_questions_caps_and_truncates(self):
        rows = [
            {"uuid": str(i), "type": "user", "content": "Q" * 400}
            for i in range(40)
        ]
        hits = list_user_questions(rows, limit=20)
        self.assertLessEqual(len(hits), 20)
        self.assertLessEqual(
            sum(len(h["snippet"]) for h in hits),
            USER_QUESTION_BUDGET_CHARS + 1,
        )
        self.assertIn(" … ", hits[0]["snippet"])
        self.assertLessEqual(len(hits[0]["snippet"]), 160)

    def test_long_question_keeps_its_closing_ask(self):
        """The ask is at the end; the index must not show only the paste."""
        rows = [{
            "uuid": "1",
            "type": "user",
            "content": ("贴一段无关日志 " * 100) + "前面问了啥，咋办？",
        }]
        snippet = list_user_questions(rows)[0]["snippet"]
        self.assertIn("前面问了啥，咋办？", snippet)
        self.assertIn("贴一段无关日志", snippet)

    def test_role_filters_keyword_hits(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = SessionLog("s", base_dir=tmp)
            log.append("user", "工单 ZX-41827 是这次唯一的追踪号")
            log.append("assistant", "记下了 ZX-41827")
            user_hits = log.search_entries("ZX-41827", role="user")
            toolish = log.search_entries("ZX-41827", role="assistant")
        self.assertEqual(len(user_hits), 1)
        self.assertEqual(user_hits[0]["type"], "user")
        self.assertEqual(toolish[0]["type"], "assistant")

    def test_assistant_tool_call_arguments_and_tool_audit_are_searchable(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = SessionLog("s", base_dir=tmp)
            log.append(
                "assistant",
                "",
                tool_calls=[
                    {
                        "id": "call_1",
                        "function": {
                            "name": "write_file",
                            "arguments": '{"file_path": "/workspace/feishu_Upload.py"}',
                        },
                    }
                ],
            )
            log.append(
                "tool_audit",
                "Uploaded doc token doxcn998877",
                tool_name="execute",
                tool_call_id="call_1",
                replay=False,
            )
            asst_hits = log.search_entries("feishu_Upload.py", role="assistant")
            tool_hits = log.search_entries("doxcn998877", role="tool")
        self.assertEqual(len(asst_hits), 1)
        self.assertEqual(asst_hits[0]["type"], "assistant")
        self.assertIn("feishu_Upload.py", asst_hits[0]["snippet"])
        self.assertEqual(len(tool_hits), 1)
        self.assertEqual(tool_hits[0]["type"], "tool")
        self.assertIn("doxcn998877", tool_hits[0]["snippet"])

    def test_search_does_not_hit_dropped_span_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = SessionLog("s", base_dir=tmp)
            log.append("user", "工单 ZX-41827 是这次唯一的追踪号")
            log.append("assistant", "记下了")
            log.append("user", "现在怎么办？")
            log.append_compact_boundary("", window_id=1)
            log.append(
                "user",
                "<context_window>\nCurrent context window 1.\n"
                "</context_window>\n\n"
                "<dropped_span>\n# Dropped span\n"
                "- user: 工单 ZX-41827 是这次唯一的追踪号\n"
                "- assistant: 记下了\n</dropped_span>\n\n"
                "现在怎么办？",
            )
            ticket = log.search_entries("ZX-41827")
            nxt = log.search_entries("现在怎么办")
            questions = [h["snippet"] for h in log.list_user_questions()]
        self.assertEqual(len(ticket), 1)
        self.assertNotIn("dropped_span", ticket[0]["snippet"])
        # The pending question sits on both sides of the boundary: the original
        # pre-boundary row and the post-boundary row that carries it inside the
        # window preamble. Only the second survives — one hit, not two.
        self.assertEqual(len(nxt), 1)
        self.assertNotIn("<context_window>", nxt[0]["snippet"])
        self.assertTrue(any("现在怎么办" in t for t in questions))
        self.assertFalse(any("<context_window>" in t for t in questions))
        self.assertFalse(any("dropped_span" in t for t in questions))
        self.assertEqual(
            [t for t in questions if "现在怎么办" in t].__len__(), 1,
            "the pending question must be listed once, not twice",
        )

    def test_chrome_only_preamble_is_not_a_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = SessionLog("s", base_dir=tmp)
            log.append(
                "user",
                "<context_window>\nCurrent context window 1.\n"
                "</context_window>\n\n"
                + WINDOW_CONTINUATION_MARK,
            )
            log.append("user", "hi")
            self.assertEqual(log.search_entries("context window"), [])
            self.assertEqual(
                [h["snippet"] for h in log.list_user_questions()],
                ["hi"],
            )

    def test_strip_window_preamble_keeps_tail_prose(self):
        folded = (
            "<context_window>\nCurrent context window 1.\n"
            "</context_window>\n\n"
            "<dropped_span>\n- user: old\n</dropped_span>\n\n"
            "现在怎么办？"
        )
        self.assertEqual(strip_window_preamble(folded), "现在怎么办？")
        self.assertEqual(strip_window_preamble("plain"), "plain")

    def test_strip_window_preamble_peels_nested_layers(self):
        """Back-to-back cuts fold a second preamble onto an already-folded row.

        Stripping only the outermost layer left an inner ``<context_window>``
        in the prose, so the row could not be matched against the bare
        question and the index listed it once per cut.
        """
        one = (
            "<context_window>\nCurrent context window 2.\n</context_window>\n\n"
            "现在怎么办？"
        )
        two = (
            "<context_window>\nCurrent context window 3.\n</context_window>\n\n"
            + one
        )
        self.assertEqual(strip_window_preamble(one), "现在怎么办？")
        self.assertEqual(strip_window_preamble(two), "现在怎么办？")

    def test_second_cut_before_an_answer_lists_the_question_once(self):
        """N>=2 cuts with no answered turn between them must not duplicate.

        The preserved tail of cut 1 is itself a preamble-bearing row, so cut 2
        nests: ``strip_window_preamble`` has to peel both layers before the
        comparison in ``drop_shadowed_by_boundary`` can match.
        """
        with tempfile.TemporaryDirectory() as tmp:
            log = SessionLog("s", base_dir=tmp)
            log.append("user", "先问工单 ZX-41827")
            log.append("assistant", "答了")
            log.append("user", "现在怎么办？")
            log.append_compact_boundary("", window_id=1)
            log.append(
                "user",
                "<context_window>\nCurrent context window 2.\n"
                "</context_window>\n\n现在怎么办？",
            )
            log.append_compact_boundary("", window_id=2)
            log.append(
                "user",
                "<context_window>\nCurrent context window 3.\n"
                "</context_window>\n\n"
                "<context_window>\nCurrent context window 2.\n"
                "</context_window>\n\n现在怎么办？",
            )
            questions = [h["snippet"] for h in log.list_user_questions()]
        self.assertEqual(
            len([q for q in questions if "现在怎么办" in q]), 1,
            "the pending question must survive N>=2 cuts exactly once",
        )
        self.assertFalse(any("<context_window>" in q for q in questions))

    def test_a_real_repeat_in_an_older_window_is_kept(self):
        """Only the tail of *this* window shadows; an older ask is real.

        The identical question answered in window 1 and asked again in window 3
        is two turns. An unbounded backward scan found the window-1 copy, byte
        equal, and wrongly dropped it.
        """
        with tempfile.TemporaryDirectory() as tmp:
            log = SessionLog("s", base_dir=tmp)
            log.append("user", "缓存该用哪个")
            log.append("assistant", "Redis")
            log.append_compact_boundary("", window_id=1)
            log.append(
                "user",
                "<context_window>\nCurrent context window 2.\n"
                "</context_window>\n\n另一个话题",
            )
            log.append("assistant", "好")
            log.append_compact_boundary("", window_id=2)
            log.append(
                "user",
                "<context_window>\nCurrent context window 3.\n"
                "</context_window>\n\n缓存该用哪个",
            )
            questions = [h["snippet"] for h in log.list_user_questions()]
        self.assertEqual(
            len([q for q in questions if "缓存该用哪个" in q]), 2,
            "an answered question from an older window is a real repeat",
        )

    def test_tail_relog_does_not_duplicate_the_pending_question(self):
        """A mid-turn compact re-appends the tail the runner already flushed.

        The write is required — ``load()`` replays only post-boundary rows — so
        the pre-boundary copy must be dropped from search/index instead. Both
        copies used to be scored, listing the pending question twice.
        """
        with tempfile.TemporaryDirectory() as tmp:
            log = SessionLog("s", base_dir=tmp)
            log.append("user", "旧问题 ZX-41827")
            log.append("assistant", "旧回答")
            # an in-turn flush wrote this turn's row before the window filled
            log.append("user", "现在怎么办？")
            log.append("assistant", "先查 JSONL")
            log.append("tool", "hit evict.py", tool_name="grep", tool_call_id="c1")
            log.append_compact_boundary("", window_id=1)
            log.append(
                "user",
                "<context_window>\nCurrent context window 1.\n"
                "</context_window>\n\n现在怎么办？",
            )
            log.append("assistant", "先查 JSONL")
            log.append("tool", "hit evict.py", tool_name="grep", tool_call_id="c1")

            questions = [h["snippet"] for h in log.list_user_questions()]
            pending = log.search_entries("现在怎么办")
            assistant = log.search_entries("先查 JSONL")
            tool_hit = log.search_entries("hit evict.py")
            old = log.search_entries("ZX-41827")
            prior = log.search_entries("旧回答")
        self.assertEqual(
            len([q for q in questions if "现在怎么办" in q]), 1,
            "the re-logged pending question must be listed once",
        )
        self.assertEqual(len(pending), 1)
        self.assertEqual(len(assistant), 1)
        self.assertEqual(len(tool_hit), 1)
        self.assertEqual(len(old), 1)
        self.assertEqual(len(prior), 1)

    def test_zero_hit_keyword_stays_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = SessionLog("s", base_dir=tmp)
            log.append("user", "那当前的note.md在哪里？")
            self.assertEqual(log.search_entries("为什么", limit=5), [])
            self.assertEqual(log.search_entries("ZX-99999", limit=5), [])
            self.assertIn("note.md", log.list_user_questions()[0]["snippet"])

    def test_automated_turns_cannot_take_the_whole_question_list(self):
        """A window that finished 20 background jobs still shows its human asks."""
        with tempfile.TemporaryDirectory() as tmp:
            log = SessionLog("s", base_dir=tmp)
            log.append("user", "把学习率降到 1e-5 重跑")
            for i in range(20):
                log.append("user", f"[Background terminal #{i} finished] exit 0", automated=True)
            hits = log.list_user_questions(limit=20)
        snippets = [h["snippet"] for h in hits]
        self.assertIn("把学习率降到 1e-5 重跑", snippets)
        self.assertEqual(len([h for h in hits if h.get("automated")]), 10)
        human = next(h for h in hits if h["snippet"] == "把学习率降到 1e-5 重跑")
        self.assertNotIn("automated", human)

    def test_fts5_fulltext_index_and_conversation_search_cover_all_five_kinds(self):
        import json
        from pathlib import Path
        from agentica.session.index import SessionIndex
        from agentica.session.trace import search_conversation

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "sess-fulltext.jsonl"
            rows = [
                {
                    "type": "user",
                    "uuid": "u1",
                    "session_id": "sess-fulltext",
                    "timestamp": "2026-12-28T01:00:00Z",
                    "content": "请检查工单 ZX-41827 的调度器",
                },
                {
                    "type": "assistant",
                    "uuid": "a1",
                    "session_id": "sess-fulltext",
                    "timestamp": "2026-12-28T01:00:05Z",
                    "content": "已完成调度器根因排查",
                    "reasoning_content": "Internal hypothesis: deadlock_mutex_v9 in queue lock",
                    "tool_calls": [
                        {"id": "tc1", "function": {"name": "grep", "arguments": '{"pattern":"lock_guard_42"}'}},
                    ],
                },
                {
                    "type": "tool",
                    "uuid": "t1",
                    "session_id": "sess-fulltext",
                    "timestamp": "2026-12-28T01:00:06Z",
                    "tool_name": "grep",
                    "tool_call_id": "tc1",
                    "content": "scheduler.py:88: acquire_token_bucket_77()",
                },
            ]
            p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

            # Single-session search_conversation covers title, user, assistant, thinking, and tool.
            conv_title = search_conversation(rows, "Release Checklist", title="Release Checklist Q4")
            self.assertEqual(conv_title[0]["kind"], "title")
            conv_think = search_conversation(rows, "deadlock_mutex_v9")
            self.assertEqual(conv_think[0]["kind"], "thinking")
            conv_tool = search_conversation(rows, "acquire_token_bucket_77")
            self.assertEqual(conv_tool[0]["kind"], "tool")

            # Cross-session SessionIndex FTS5 incremental sync + search.
            idx = SessionIndex(str(Path(tmp) / "session_index.db"), projects_dir=tmp)
            try:
                n1 = idx.sync_fulltext([("sess-fulltext", p, "/repo", "Release Checklist Q4")])
                self.assertGreaterEqual(n1, 5)
                # Second sync without changes is an O(1) no-op.
                self.assertEqual(idx.sync_fulltext([("sess-fulltext", p, "/repo", "Release Checklist Q4")]), 0)

                # Title, CJK bigram ("工单号" -> "工单"), assistant, thinking, tool all hit.
                self.assertEqual(idx.search_fulltext("Release Checklist")["sess-fulltext"][0]["kind"], "title")
                self.assertEqual(idx.search_fulltext("工单号")["sess-fulltext"][0]["kind"], "user")
                self.assertEqual(idx.search_fulltext("根因排查")["sess-fulltext"][0]["kind"], "assistant")
                self.assertEqual(idx.search_fulltext("deadlock_mutex_v9")["sess-fulltext"][0]["kind"], "thinking")
                self.assertEqual(idx.search_fulltext("acquire_token_bucket_77")["sess-fulltext"][0]["kind"], "tool")

                # Appending a new turn incrementally indexes only the new bytes.
                with open(p, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps({
                        "type": "user",
                        "uuid": "u2",
                        "session_id": "sess-fulltext",
                        "timestamp": "2026-12-28T01:02:00Z",
                        "content": "followup_token_omega99",
                    }) + "\n")
                self.assertEqual(idx.sync_fulltext([("sess-fulltext", p, "/repo", "Release Checklist Q4")]), 1)
                hits2 = idx.search_fulltext("followup_token_omega99")["sess-fulltext"]
                self.assertEqual(hits2[0]["turn"], 2)
                self.assertEqual(hits2[0]["kind"], "user")

                # Clearing title removes stale title doc from FTS.
                idx.sync_fulltext([("sess-fulltext", p, "/repo", "")])
                self.assertEqual(idx.search_fulltext("Release Checklist"), {})

                # NUL characters in query do not raise sqlite3.OperationalError.
                self.assertEqual(idx.search_fulltext("\x00"), {})
                self.assertEqual(idx.search_fulltext("a\x00b"), {})

                # session_ids pushdown: hundreds of decoy hits in another session must not starve target.
                decoy_p = Path(tmp) / "sess-decoy.jsonl"
                with open(decoy_p, "w", encoding="utf-8") as fh:
                    for i in range(450):
                        fh.write(json.dumps({
                            "type": "tool",
                            "uuid": f"decoy-{i}",
                            "session_id": "sess-decoy",
                            "tool_name": "execute",
                            "timestamp": "2026-12-28T01:03:00Z",
                            "content": f"shared_common_token row {i}",
                        }) + "\n")
                with open(p, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps({
                        "type": "assistant",
                        "uuid": "a-shared",
                        "session_id": "sess-fulltext",
                        "timestamp": "2026-12-28T01:04:00Z",
                        "content": "shared_common_token inside target project",
                    }) + "\n")
                idx.sync_fulltext([
                    ("sess-decoy", decoy_p, "/other", "Decoy"),
                    ("sess-fulltext", p, "/repo", ""),
                ])
                scoped = idx.search_fulltext("shared_common_token", session_ids=["sess-fulltext"])
                self.assertIn("sess-fulltext", scoped)

                # Malformed/flat tool_calls in _entry_text never raise KeyError.
                from agentica.session.search import _entry_text
                flat_text = _entry_text({
                    "type": "assistant",
                    "content": "done",
                    "tool_calls": ["not-a-dict", {"name": "flat_tool", "arguments": {"k": 1}}],
                })
                self.assertIn("flat_tool", flat_text)
            finally:
                idx.close()


if __name__ == "__main__":
    unittest.main()

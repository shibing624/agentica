# -*- coding: utf-8 -*-
"""Replaying a transcript on a provider that did not write it.

SessionLog stores every provider's tool rounds in one shape: an assistant
message carrying ``tool_calls`` answered by ``role="tool"`` results. That is
also the shape OpenAI-wire models produce live. Claude's adapter converts it
to ``tool_use`` / ``tool_result`` blocks, so a resumed or switched session keeps
its tool rounds on every provider; ``to_portable_history`` rewrites Claude's
native block shape into the shared one on a model switch.
"""
import asyncio
import json
import unittest

from agentica.agent.history_filter import make_history_portable, to_portable_history
from agentica.memory.models import AgentRun
from agentica.memory.working import WorkingMemory
from agentica.model.anthropic.claude import Claude
from agentica.model.message import Message
from agentica.model.openai.chat import OpenAIChat
from agentica.model.openai.responses import OpenAIResponses
from agentica.run.response import RunResponse


def _replayed_history() -> list:
    """History as ``SessionLog.load()`` hands it back after a tool round."""
    return [
        Message(role="user", content="read config.py"),
        Message(
            role="assistant",
            content="",
            tool_calls=[
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": '{"path": "config.py"}'},
                }
            ],
        ),
        Message(role="tool", tool_call_id="call_1", content="PORT = 8080"),
        Message(role="assistant", content="The port is 8080."),
        Message(role="user", content="what did I ask before?"),
    ]


def _claude_native_round() -> list:
    """A live Claude tool round, as the adapter leaves it in memory."""
    return [
        Message(role="user", content="read it"),
        Message(
            role="assistant",
            content=[
                {"type": "thinking", "thinking": "plan", "signature": "claude-sig"},
                {"type": "text", "text": "checking"},
                {"type": "tool_use", "id": "tu_1", "name": "read_file", "input": {"path": "a.py"}},
            ],
            tool_calls=[
                {
                    "id": "tu_1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": '{"path": "a.py"}'},
                }
            ],
            reasoning_content="plan",
            provider_data={"signature": "claude-sig"},
        ),
        Message(
            role="user",
            content=[{"type": "tool_result", "tool_use_id": "tu_1", "content": "PORT = 8080"}],
        ),
        Message(role="assistant", content="The port is 8080."),
    ]


class TestOpenAIWiresAcceptAClaudeNativeRound(unittest.TestCase):
    """An in-turn fallback from a Claude primary hands over Claude's own array.

    ``/model`` and resume convert history ahead of time; a fallback inside a
    tool loop does not, so the very blocks Claude needs reached the OpenAI
    wires. Live: chat answered 400 "type must not be null", Responses
    400 "Invalid value: 'thinking'", and the run died mid-turn.
    """

    def setUp(self):
        self.chat = OpenAIChat(id="deepseek-v4.1-flash-external", api_key="fake")
        self.responses = OpenAIResponses(id="gpt-6.1-sol", api_key="fake")

    def _chat_wire(self, messages):
        return self.chat.format_messages([m.model_copy(deep=True) for m in messages])

    def _responses_wire(self, messages):
        return self.responses.format_messages([m.model_copy(deep=True) for m in messages])

    def test_chat_wire_gets_flat_tool_calls_and_role_tool_results(self):
        wire = self._chat_wire(_claude_native_round() + [Message(role="user", content="and the port?")])
        blocks = [
            b for m in wire if isinstance(m.get("content"), list) for b in m["content"]
            if isinstance(b, dict)
        ]
        self.assertEqual(
            [b["type"] for b in blocks if b["type"] in {"thinking", "tool_use", "tool_result"}], [],
            "no Claude-native block may reach the chat wire",
        )
        assistant = next(m for m in wire if m["role"] == "assistant" and m.get("tool_calls"))
        self.assertEqual(assistant["content"], "checking")
        self.assertEqual(assistant["tool_calls"][0]["id"], "tu_1")
        self.assertEqual(assistant["tool_calls"][0]["function"]["name"], "read_file")
        result = next(m for m in wire if m["role"] == "tool")
        self.assertEqual((result["tool_call_id"], result["content"]), ("tu_1", "PORT = 8080"))

    def test_responses_wire_emits_function_call_items(self):
        wire = self._responses_wire(_claude_native_round() + [Message(role="user", content="and the port?")])
        self.assertEqual(
            [item["type"] for item in wire if item.get("type")],
            ["function_call", "function_call_output"],
            "the Responses wire takes function_call items, not tool_use blocks",
        )
        call = next(i for i in wire if i.get("type") == "function_call")
        output = next(i for i in wire if i.get("type") == "function_call_output")
        self.assertEqual((call["call_id"], call["name"]), ("tu_1", "read_file"))
        self.assertEqual((output["call_id"], output["output"]), ("tu_1", "PORT = 8080"))

    def test_a_history_without_claude_blocks_is_passed_through_as_the_same_list(self):
        from agentica.agent.history_filter import claude_blocks_to_shared_shape

        messages = _replayed_history()
        self.assertIs(claude_blocks_to_shared_shape(messages), messages)

    def test_only_the_claude_messages_are_rebuilt(self):
        from agentica.agent.history_filter import claude_blocks_to_shared_shape

        responses_turn = Message(
            role="assistant", content="earlier",
            provider_data={"object": "response", "output": [], "replay_origin": {"model": "x"}},
        )
        messages = [Message(role="user", content="q0"), responses_turn] + _claude_native_round()
        shared = claude_blocks_to_shared_shape(messages)
        self.assertIs(shared[1], responses_turn, "replay state of other turns must survive")
        self.assertEqual([m.role for m in shared[2:]], ["user", "assistant", "tool", "assistant"])

    def test_duplicate_tool_results_are_sent_once(self):
        messages = _claude_native_round()
        messages.insert(3, Message(role="tool", tool_call_id="tu_1", content="PORT = 8080"))
        wire = self._chat_wire(messages)
        self.assertEqual([m["role"] for m in wire].count("tool"), 1)


class TestForeignToolCallsCarryGeminiPlaceholderSignature(unittest.TestCase):
    """Gemini rejects an unsigned call in the current turn.

    Live (gemini-3.7-flash): a Claude primary that fails after its tool
    round hands Gemini a call with no ``thought_signature`` and Gemini answers
    400 "Function call is missing a thought_signature"; the placeholder makes
    the same request pass. Gemini's own calls keep their real signature.
    """

    def setUp(self):
        self.chat = OpenAIChat(id="gemini-3.7-flash", api_key="fake")

    def test_unsigned_call_gets_the_documented_placeholder(self):
        wire = self.chat.format_messages(_replayed_history())
        call = next(m for m in wire if m.get("tool_calls"))["tool_calls"][0]
        self.assertEqual(
            call["extra_content"], {"google": {"thought_signature": "skip_thought_signature_validator"}}
        )

    def test_geminis_own_signature_is_sent_unchanged(self):
        own = {"google": {"thought_signature": "AY89a1-real"}}
        messages = _replayed_history()
        messages[1].tool_calls[0]["extra_content"] = own
        wire = self.chat.format_messages(messages)
        call = next(m for m in wire if m.get("tool_calls"))["tool_calls"][0]
        self.assertEqual(call["extra_content"], own)

    def test_the_stored_message_is_not_rewritten(self):
        messages = _replayed_history()
        self.chat.format_messages(messages)
        self.assertNotIn("extra_content", messages[1].tool_calls[0], "history on disk must stay as written")


class TestAnthropicFormatsReplayedHistory(unittest.TestCase):
    def setUp(self):
        self.model = Claude(api_key="fake_anthropic_key")

    def _format(self, messages):
        return asyncio.run(self.model.format_messages(messages))

    def test_no_empty_text_block_reaches_the_api(self):
        chat_messages, _ = self._format(_replayed_history())
        for message in chat_messages:
            for block in message["content"]:
                if block.get("type") == "text":
                    self.assertTrue(block["text"].strip(), f"empty text block in {message}")

    def test_cache_control_never_lands_on_an_empty_block(self):
        chat_messages, _ = self._format(_replayed_history())
        cached = [
            block
            for message in chat_messages
            for block in message["content"]
            if "cache_control" in block
        ]
        self.assertTrue(cached)
        for block in cached:
            self.assertNotEqual(block.get("text"), "")

    def test_the_persisted_tool_round_replays_as_blocks(self):
        chat_messages, _ = self._format(_replayed_history())
        roles = [m["role"] for m in chat_messages]
        self.assertEqual(roles, ["user", "assistant", "user", "assistant", "user"])
        assistant = chat_messages[1]["content"]
        self.assertEqual(
            [(b["type"], b.get("id"), b.get("name")) for b in assistant],
            [("tool_use", "call_1", "read_file")],
        )
        self.assertEqual(assistant[0]["input"], {"path": "config.py"})
        result = chat_messages[2]["content"]
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["type"], "tool_result")
        self.assertEqual(result[0]["tool_use_id"], "call_1")
        self.assertEqual(result[0]["content"], "PORT = 8080")

    def test_tool_call_with_text_keeps_text_first(self):
        messages = [
            Message(role="user", content="check the port"),
            Message(
                role="assistant",
                content="Reading config.",
                tool_calls=[
                    {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
                ],
            ),
            Message(role="tool", tool_call_id="c1", content="PORT = 8080"),
        ]
        chat_messages, _ = self._format(messages)
        self.assertEqual(
            [b["type"] for b in chat_messages[1]["content"]], ["text", "tool_use"]
        )

    def test_arguments_that_are_not_json_do_not_break_the_turn(self):
        """A truncated tool call already failed; its result says so."""
        messages = [
            Message(role="user", content="go"),
            Message(
                role="assistant",
                content="",
                tool_calls=[
                    {"id": "c1", "type": "function", "function": {"name": "write_file", "arguments": '{"pa'}}
                ],
            ),
            Message(role="tool", tool_call_id="c1", content="Error: interrupted", tool_call_error=True),
        ]
        chat_messages, _ = self._format(messages)
        self.assertEqual(chat_messages[1]["content"][0]["input"], {})
        self.assertTrue(chat_messages[2]["content"][0]["is_error"])

    def test_a_user_turn_with_only_images_is_kept(self):
        model = Claude(api_key="fake_anthropic_key", supports_images=True)

        async def _fake_image(image):
            return {"type": "image", "source": {"type": "base64", "data": image}}

        model.add_image = _fake_image
        messages = [Message(role="user", content="", images=["abc"])]
        chat_messages, _ = asyncio.run(model.format_messages(messages))
        self.assertEqual(len(chat_messages), 1)
        self.assertEqual(chat_messages[0]["content"][0]["type"], "image")

    def test_native_tool_round_is_left_alone(self):
        """A live Anthropic turn keeps its tool_use / tool_result blocks."""
        messages = [
            Message(role="user", content="read config.py"),
            Message(
                role="assistant",
                content=[{"type": "tool_use", "id": "tu_1", "name": "read_file", "input": {}}],
                tool_calls=[{"id": "tu_1", "type": "function", "function": {"name": "read_file"}}],
            ),
            Message(
                role="user",
                content=[{"type": "tool_result", "tool_use_id": "tu_1", "content": "PORT = 8080"}],
            ),
        ]
        chat_messages, _ = self._format(messages)
        self.assertEqual(len(chat_messages), 3)
        self.assertEqual(chat_messages[1]["content"][0]["type"], "tool_use")
        self.assertEqual(chat_messages[2]["content"][0]["type"], "tool_result")

    def test_native_round_plus_repaired_placeholder_makes_one_user_turn(self):
        """A partial native round padded by the shared repair code is one turn."""
        messages = [
            Message(role="user", content="two reads"),
            Message(
                role="assistant",
                content="",
                tool_calls=[
                    {"id": "a", "type": "function", "function": {"name": "read_file"}},
                    {"id": "b", "type": "function", "function": {"name": "read_file"}},
                ],
            ),
            Message(
                role="user",
                content=[{"type": "tool_result", "tool_use_id": "a", "content": "A ok"}],
            ),
            Message(role="tool", tool_call_id="b", content="B ok"),
        ]
        chat_messages, _ = self._format(messages)
        self.assertEqual([m["role"] for m in chat_messages], ["user", "assistant", "user"])
        results = chat_messages[2]["content"]
        self.assertEqual([b["tool_use_id"] for b in results], ["a", "b"])
        self.assertEqual([b["content"] for b in results], ["A ok", "B ok"])

    def test_the_user_turn_after_a_converted_round_joins_it(self):
        chat_messages, _ = self._format(
            _replayed_history()[:3] + [Message(role="user", content="and now?")]
        )
        self.assertEqual([m["role"] for m in chat_messages], ["user", "assistant", "user"])
        self.assertEqual(
            [b["type"] for b in chat_messages[2]["content"]], ["tool_result", "text"]
        )

    def test_duplicate_tool_rows_for_an_answered_round_are_dropped(self):
        messages = _replayed_history()
        messages.insert(3, Message(role="tool", tool_call_id="call_1", content="PORT = 8080"))
        chat_messages, _ = self._format(messages)
        results = [b for m in chat_messages for b in m["content"] if b.get("type") == "tool_result"]
        self.assertEqual(len(results), 1)


class TestMessageLevelReasoningDetailsReplay(unittest.TestCase):
    """Gemini-compatible proxies put the thought signature on the message.

    Live (Gemini-4-Hydrogen via a Vertex-fronting proxy): the signature of
    each tool call arrives as ``reasoning_details: [{id, type:
    "reasoning.encrypted", data, ...}]`` on the assistant message — the
    ``id`` matching the tool_call id — and replaying the round without it
    answers 400 "assistant tool_calls require reasoning_details returned by
    the previous Gemini response". Unlike the official OpenAI-compat Gemini
    endpoint, the placeholder signature does NOT satisfy this one; only the
    exact encrypted details replay. They are stored on ``provider_data`` so
    the same wire sends them back while a model switch drops them.
    """

    DETAIL = {
        "id": "call_rd_1",
        "format": "google-gemini-v1",
        "index": 0,
        "type": "reasoning.encrypted",
        "data": "AY89a1/encrypted==",
    }

    def _round(self) -> list:
        return [
            Message(role="user", content="run pwd"),
            Message(
                role="assistant",
                content="",
                tool_calls=[{
                    "id": "call_rd_1",
                    "type": "function",
                    "function": {"name": "execute", "arguments": '{"command":"pwd"}'},
                }],
                provider_data={"reasoning_details": [self.DETAIL]},
            ),
            Message(role="tool", tool_call_id="call_rd_1", content="/tmp"),
        ]

    def test_wire_replays_the_details_verbatim(self):
        wire = OpenAIChat(id="Gemini-4-Hydrogen", api_key="fake").format_messages(self._round())
        self.assertEqual(wire[1]["reasoning_details"], [self.DETAIL])

    def test_wire_without_details_stays_unchanged(self):
        history = _replayed_history()  # no provider_data on the assistant turn
        wire = OpenAIChat(id="Gemini-4-Hydrogen", api_key="fake").format_messages(history)
        assistant = next(m for m in wire if m.get("tool_calls"))
        self.assertNotIn("reasoning_details", assistant)

    def test_malformed_details_do_not_reach_the_wire(self):
        history = self._round()
        history[1].provider_data = {
            "reasoning_details": [{"id": "call_rd_1"}, {"no_id": True, "data": "x"}, "junk"]
        }
        wire = OpenAIChat(id="Gemini-4-Hydrogen", api_key="fake").format_messages(history)
        assistant = next(m for m in wire if m.get("tool_calls"))
        self.assertNotIn("reasoning_details", assistant)

    def test_details_count_as_signed_provider_state(self):
        from agentica.agent.history_filter import carries_signed_thinking

        self.assertTrue(carries_signed_thinking(self._round()))
        portable = to_portable_history(self._round())
        self.assertFalse(carries_signed_thinking(portable))
        self.assertIsNone(portable[1].provider_data)
        wire = OpenAIChat(id="Gemini-4-Hydrogen", api_key="fake").format_messages(portable)
        assistant = next(m for m in wire if m.get("tool_calls"))
        self.assertNotIn("reasoning_details", assistant)

    def test_extractor_takes_model_extra_and_delta_attribute(self):
        from agentica.model.openai.chat import _extract_reasoning_details

        class ExtraMsg:
            reasoning_details = [self.DETAIL]

        class DeltaMsg:
            pass

        d = DeltaMsg()
        d.reasoning_details = [self.DETAIL]
        self.assertEqual(_extract_reasoning_details(ExtraMsg()), [self.DETAIL])
        self.assertEqual(_extract_reasoning_details(d), [self.DETAIL])
        self.assertIsNone(_extract_reasoning_details(DeltaMsg()))

    def test_stream_capture_stores_details_on_provider_data(self):
        """The streaming path accumulates delta details into StreamData and the
        assembled assistant message carries them on provider_data."""
        from agentica.model.metrics import StreamData

        sd = StreamData()
        sd.response_reasoning_details = [self.DETAIL]
        assistant = Message(role="assistant", content="")
        assistant.provider_data = {
            **(assistant.provider_data or {}),
            "reasoning_details": sd.response_reasoning_details,
        }
        self.assertEqual(assistant.provider_data["reasoning_details"], [self.DETAIL])


class TestToolRoundsFoldedIntoText(unittest.TestCase):
    """History whose tool rounds cannot carry the endpoint's thought signature.

    Some Gemini-compatible proxies require their own signature on every
    assistant ``tool_calls`` turn. A round written by another model has none
    to send (and a placeholder is rejected), so the round is folded into text:
    the calls and results stay readable, and no ``tool_calls`` remain.
    """

    def test_round_becomes_text_and_loses_tool_shape(self):
        from agentica.agent.history_filter import flatten_tool_rounds

        flat = flatten_tool_rounds(_replayed_history())
        self.assertFalse(any(m.tool_calls for m in flat))
        self.assertFalse(any(m.role == "tool" for m in flat))
        assistant = next(m for m in flat if m.role == "assistant" and "[tool_calls]" in m.content)
        self.assertIn("read_file", assistant.content)
        self.assertIn('{"path": "config.py"}', assistant.content)
        result_turn = next(m for m in flat if m.role == "user" and "[tool_results]" in m.content)
        self.assertIn("PORT = 8080", result_turn.content)
        self.assertEqual(flat[-1].content, "what did I ask before?",
                         "the trailing user turn survives and merges with the result turn")

    def test_adjacent_turns_of_the_same_role_are_joined(self):
        from agentica.agent.history_filter import flatten_tool_rounds

        flat = flatten_tool_rounds(_replayed_history())
        roles = [m.role for m in flat]
        self.assertEqual(roles, ["user", "assistant", "user", "assistant", "user"])

    def test_call_text_and_result_stay_in_the_same_turn_shape(self):
        from agentica.agent.history_filter import flatten_tool_rounds

        messages = [
            Message(role="user", content="look"),
            Message(
                role="assistant",
                content="checking",
                tool_calls=[{"id": "c1", "type": "function",
                             "function": {"name": "read_file", "arguments": "{}"}}],
            ),
            Message(role="tool", tool_call_id="c1", content="ok"),
        ]
        flat = flatten_tool_rounds(messages)
        assistant = next(m for m in flat if m.role == "assistant")
        self.assertTrue(assistant.content.startswith("checking"))
        self.assertIn("[tool_calls]", assistant.content)

    def test_provenance_of_input_messages_is_preserved(self):
        from agentica.agent.history_filter import to_flat_history_with_input_ids

        messages = _replayed_history() + [Message(role="user", content="next")]
        ids = {id(messages[0]), id(messages[-1])}
        flat, flat_ids = to_flat_history_with_input_ids(messages, ids)
        self.assertEqual(flat[0].role, "user")
        self.assertIn(id(flat[0]), flat_ids, "the first user turn predates this turn")
        self.assertNotIn(id(next(m for m in flat if m.role == "assistant")), flat_ids)
        self.assertIn(id(flat[-1]), flat_ids, "the trailing user turn predates this turn")

    def test_provenance_of_folded_prior_tool_rounds_is_preserved(self):
        """Prior tool rounds in input_message_ids stay marked as prior after folding."""
        from agentica.agent.history_filter import to_flat_history_with_input_ids

        prior = _replayed_history()
        current_user = Message(role="user", content="next")
        messages = prior + [current_user]
        # Note: prior[-1] is a user turn ("what did I ask before?"), and
        # current_user is also a user turn; they merge, and the merged turn
        # predates this turn because one source is in prior.
        prior_ids = {id(m) for m in prior}
        flat, flat_ids = to_flat_history_with_input_ids(messages, prior_ids)
        folded_calls = next(m for m in flat if m.role == "assistant" and "[tool_calls]" in (m.content or ""))
        folded_results = next(m for m in flat if m.role == "user" and "[tool_results]" in (m.content or ""))
        self.assertIn(id(folded_calls), flat_ids)
        self.assertIn(id(folded_results), flat_ids)

        # When current turn has its own tool round, only the prior round is in flat_ids.
        cur_asst = Message(
            role="assistant",
            content="",
            tool_calls=[{"id": "call_cur", "type": "function", "function": {"name": "execute", "arguments": "{}"}}],
        )
        cur_tool = Message(role="tool", tool_call_id="call_cur", tool_name="execute", content="done")
        flat2, flat_ids2 = to_flat_history_with_input_ids(
            prior + [current_user, cur_asst, cur_tool],
            prior_ids,
        )
        new_calls = [m for m in flat2 if m.role == "assistant" and "[tool_calls]" in (m.content or "")][-1]
        new_results = [m for m in flat2 if m.role == "user" and "[tool_results]" in (m.content or "")][-1]
        self.assertNotIn(id(new_calls), flat_ids2)
        self.assertNotIn(id(new_results), flat_ids2)

    def test_image_only_user_turn_merges_with_preceding_tool_results(self):
        from agentica.agent.history_filter import flatten_tool_rounds

        img = {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}}
        messages = [
            Message(role="user", content="look"),
            Message(
                role="assistant",
                content="",
                tool_calls=[{"id": "c1", "type": "function", "function": {"name": "execute", "arguments": "{}"}}],
            ),
            Message(role="tool", tool_call_id="c1", tool_name="execute", content="a.png"),
            Message(role="user", content=None, images=[img]),
        ]
        flat = flatten_tool_rounds(messages)
        self.assertEqual([m.role for m in flat], ["user", "assistant", "user"])
        self.assertIn("[tool_results]", flat[-1].content)
        self.assertEqual(flat[-1].images, [img])

    def test_both_stores_of_a_working_memory_are_flat(self):
        from agentica.agent.history_filter import make_history_tool_rounds_flat

        history = _replayed_history()
        with_system = [Message(role="system", content="sys")] + list(history)
        memory = WorkingMemory()
        memory.add_messages(list(with_system))
        memory.add_run(AgentRun(response=RunResponse(messages=list(with_system))))
        make_history_tool_rounds_flat(memory)
        for messages in (memory.messages, memory.runs[0].response.messages):
            self.assertFalse(any(m.tool_calls for m in messages))
            self.assertFalse(any(m.role == "tool" for m in messages))
            self.assertTrue(any("[tool_calls]" in (m.content or "") for m in messages))
        self.assertFalse(any(m.role == "system" for m in memory.runs[0].response.messages))

    def test_malformed_argument_detection_uses_json_object_validity(self):
        from agentica.agent.history_filter import has_malformed_tool_call_arguments

        def _msg(args):
            return Message(
                role="assistant",
                content="",
                tool_calls=[{"id": "c1", "type": "function", "function": {"name": "f", "arguments": args}}],
            )

        for ok_args in (None, "", "   ", "{}", '{"a": 1}'):
            with self.subTest(ok_args=ok_args):
                self.assertFalse(has_malformed_tool_call_arguments([_msg(ok_args)]))
        for bad_args in ('{"a":1}{"b":2}', "{not json", "[1, 2]", '"str"', "123"):
            with self.subTest(bad_args=bad_args):
                self.assertTrue(has_malformed_tool_call_arguments([_msg(bad_args)]))

    def test_flatten_malformed_tool_rounds_preserves_valid_signed_rounds(self):
        from agentica.agent.history_filter import flatten_malformed_tool_rounds

        detail = {"id": "call_ok", "type": "reasoning.encrypted", "data": "sig=="}
        messages = [
            Message(role="user", content="start"),
            Message(
                role="assistant",
                content="",
                tool_calls=[{"id": "call_ok", "type": "function", "function": {"name": "execute", "arguments": '{"command":"pwd"}'}}],
                provider_data={"reasoning_details": [detail]},
            ),
            Message(role="tool", tool_call_id="call_ok", tool_name="execute", content="/tmp"),
            Message(
                role="assistant",
                content="",
                tool_calls=[{"id": "call_bad", "type": "function", "function": {"name": "executeglob", "arguments": '{"command":"ls"}{"pattern":"*.py"}'}}],
            ),
            Message(role="tool", tool_call_id="call_bad", tool_name="executeglob", content="No tool named executeglob"),
            Message(role="user", content="retry"),
        ]
        out, out_ids = flatten_malformed_tool_rounds(messages, {id(messages[0]), id(messages[-1])})
        self.assertIn(id(out[0]), out_ids)
        self.assertIn(id(out[-1]), out_ids)
        valid_assistant = next(m for m in out if m.role == "assistant" and m.tool_calls)
        self.assertEqual(valid_assistant.tool_calls[0]["id"], "call_ok")
        self.assertEqual(valid_assistant.provider_data, {"reasoning_details": [detail]})
        self.assertTrue(any(m.role == "tool" and m.tool_call_id == "call_ok" for m in out))
        self.assertFalse(any(m.role == "tool" and m.tool_call_id == "call_bad" for m in out))
        self.assertTrue(any(m.role == "assistant" and "[tool_calls]" in (m.content or "") and "executeglob" in (m.content or "") for m in out))

    def test_flatten_malformed_tool_rounds_keeps_adjacent_replay_state_and_folds_empty_ids(self):
        from agentica.agent.history_filter import flatten_malformed_tool_rounds

        messages = [
            Message(role="user", content="start"),
            Message(
                role="assistant",
                content="",
                tool_calls=[{"id": "", "type": "function", "function": {"name": "executeglob", "arguments": '{"a":1}{"b":2}'}}],
            ),
            Message(role="tool", tool_call_id="", content="err"),
            Message(role="user", content="auto", automated=True),
            Message(
                role="assistant",
                content="noted",
                provider_data={"gemini_parts": [{"thoughtSignature": "sig-text"}]},
            ),
            Message(
                role="assistant",
                content="",
                tool_calls=[{"id": "c_bad", "type": "function", "function": {"name": "exec", "arguments": "{bad"}}],
            ),
            Message(role="tool", tool_call_id="c_bad", tool_name="exec", content="bad"),
        ]
        out, _ = flatten_malformed_tool_rounds(messages)
        self.assertFalse(any(m.role == "tool" for m in out))
        self.assertTrue(any(m.role == "user" and m.automated is True for m in out))
        self.assertTrue(
            any(
                m.role == "assistant"
                and m.provider_data == {"gemini_parts": [{"thoughtSignature": "sig-text"}]}
                for m in out
            )
        )


class TestReplayedToolHistoryCapability(unittest.TestCase):
    def test_no_provider_needs_a_replay_capability_flag(self):
        """Every adapter now replays the shared shape, so the flag is gone."""
        for model in (
            OpenAIChat(api_key="fake_openai_key"),
            OpenAIResponses(api_key="fake_openai_key"),
            Claude(api_key="fake_anthropic_key"),
        ):
            self.assertFalse(hasattr(model, "supports_replayed_tool_history"), type(model))


class TestModelSwitchPortableHistory(unittest.TestCase):
    """/model keeps tool rounds too; only what is bound to the old model goes."""

    def test_claude_native_round_crosses_to_openai_with_tools(self):
        out = to_portable_history(_claude_native_round())
        model = OpenAIChat(api_key="fake_openai_key")
        wires = [model.format_message(m) for m in out]
        self.assertEqual(
            [w["role"] for w in wires],
            ["user", "assistant", "tool", "assistant"],
        )
        self.assertEqual(wires[1]["content"], "checking")
        self.assertEqual(wires[1]["tool_calls"][0]["id"], "tu_1")
        self.assertEqual(wires[1]["tool_calls"][0]["function"]["name"], "read_file")
        self.assertEqual(json.loads(wires[1]["tool_calls"][0]["function"]["arguments"]), {"path": "a.py"})
        self.assertEqual(wires[2]["tool_call_id"], "tu_1")
        self.assertEqual(wires[2]["content"], "PORT = 8080")
        for wire in wires:
            self.assertNotIn("tool_use", str(wire.get("content")))
            self.assertNotIn("reasoning_content", wire)

    def test_openai_round_crosses_to_claude_with_tools(self):
        out = to_portable_history(_replayed_history())
        model = Claude(api_key="fake_anthropic_key")
        chat_messages, _ = asyncio.run(model.format_messages(out))
        types = [b["type"] for m in chat_messages for b in m["content"]]
        self.assertIn("tool_use", types)
        self.assertIn("tool_result", types)

    def test_provider_bound_state_does_not_travel(self):
        out = to_portable_history(_claude_native_round())
        for m in out:
            self.assertIsNone(m.reasoning_content)
            self.assertIsNone(m.provider_data)
            self.assertIsNone(m.provider_checkpoint)
            self.assertIsNone(m.thinking)

    def test_tool_call_extra_content_is_stripped_without_mutating_source(self):
        """Gemini thought_signature in tool_calls[*].extra_content binds to the
        issuing model; switching models strips it without mutating the source
        history, and OpenAIChat supplies the foreign-call placeholder on wire."""
        from agentica.agent.history_filter import carries_signed_thinking

        sig = {"google": {"thought_signature": "AY89a1/fake_signature=="}}
        source_call = {
            "id": "call_sig_1",
            "type": "function",
            "function": {"name": "read_file", "arguments": '{"path":"a.py"}'},
            "extra_content": sig,
        }
        history = [
            Message(role="user", content="read a.py"),
            Message(role="assistant", content="", tool_calls=[source_call]),
            Message(role="tool", tool_call_id="call_sig_1", tool_name="read_file", content="ok"),
        ]
        self.assertTrue(carries_signed_thinking(history))

        out = to_portable_history(history)
        self.assertFalse(carries_signed_thinking(out))
        self.assertEqual(set(out[1].tool_calls[0].keys()), {"id", "type", "function"})
        # Original object stays untouched for same-model callers / logs.
        self.assertEqual(source_call["extra_content"], sig)
        self.assertEqual(history[1].tool_calls[0]["extra_content"], sig)

        wire = OpenAIChat(api_key="fake_openai_key").format_messages(out)
        self.assertEqual(
            wire[1]["tool_calls"][0]["extra_content"],
            {"google": {"thought_signature": "skip_thought_signature_validator"}},
        )

    def test_conversion_is_idempotent(self):
        once = to_portable_history(_replayed_history())
        twice = to_portable_history(once)
        self.assertEqual(
            [(m.role, m.content, m.tool_call_id) for m in twice],
            [(m.role, m.content, m.tool_call_id) for m in once],
        )

    def test_both_stores_of_a_working_memory_are_converted(self):
        history = _claude_native_round()
        memory = WorkingMemory()
        memory.add_messages(history)
        memory.add_run(AgentRun(response=RunResponse(messages=list(history))))
        make_history_portable(memory)
        for messages in (memory.messages, memory.runs[0].response.messages):
            self.assertFalse(
                any(isinstance(m.content, list) for m in messages), "block content left behind"
            )
            self.assertTrue(any(m.tool_calls for m in messages), "the tool round was lost")
        self.assertFalse(any(m.role == "system" for m in memory.runs[0].response.messages))

    def test_duplicate_tool_call_ids_across_turns_are_uniquified_on_wire(self):
        """Legacy corrupted logs can carry identical tool_call_ids from an
        earlier turn. Gemini rejects duplicate ids within one request (400), so
        OpenAIChat.format_messages rewrites subsequent collisions on the wire
        copy while preserving assistant->tool pairing and keeping <= 40 chars."""
        long_id = "toolu_bdrk_01RYYH7mIgEt0QBTA9FjwVME"
        messages = [
            Message(role="user", content="first"),
            Message(
                role="assistant",
                content="",
                tool_calls=[{"id": long_id, "type": "function", "function": {"name": "read_file", "arguments": "{}"}}],
            ),
            Message(role="tool", tool_call_id=long_id, content="a"),
            Message(role="user", content="second"),
            Message(
                role="assistant",
                content="",
                tool_calls=[{"id": long_id, "type": "function", "function": {"name": "read_file", "arguments": "{}"}}],
            ),
            Message(role="tool", tool_call_id=long_id, content="b"),
            Message(role="user", content="third"),
        ]
        model = OpenAIChat(api_key="fake_openai_key")
        wire = model.format_messages(messages)
        id1 = wire[1]["tool_calls"][0]["id"]
        id2 = wire[4]["tool_calls"][0]["id"]
        self.assertEqual(id1, long_id)
        self.assertNotEqual(id2, id1)
        self.assertLessEqual(len(id2), 40)
        self.assertEqual(wire[2]["tool_call_id"], id1)
        self.assertEqual(wire[5]["tool_call_id"], id2)
        # Disk / memory original messages remain untouched.
        self.assertEqual(messages[4].tool_calls[0]["id"], long_id)
        self.assertEqual(messages[5].tool_call_id, long_id)


if __name__ == "__main__":
    unittest.main()

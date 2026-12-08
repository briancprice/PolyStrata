"""Unit and HTTP tests for Gemma 4 OutputParser edge cases and recovery."""
from __future__ import annotations

import http.client
import json
import tempfile
import unittest
from pathlib import Path

from serve.frontend import OutputParser, parse_gemma_tool_call
from serve.server import (
    MockEngine,
    disable_conversation_cache_spill_args,
    parse_strata_pin,
    serve,
)
from serve.test_family_parsers import TOOL, reply, service

Q = '<|"|>'


def _collect(parser: OutputParser, chunks: list[str], reason: str | None = None):
    events = []
    for chunk in chunks:
        events.extend(parser.feed(chunk))
    events.extend(parser.finish(reason=reason))
    return events


def _split_1char(text: str) -> list[str]:
    return list(text)


class Gemma4ParserTests(unittest.TestCase):
    def _tools(self, *names: str) -> list[dict]:
        return [{"name": n, "parameters": {"type": "object", "properties": {}}} for n in names]

    def test_standard_thought_and_call_whole_and_1char(self):
        raw = f"<|channel>thought\nNeed weather.<channel|><|tool_call>call:get_weather{{city:{Q}Paris{Q}}}<tool_call|>"
        for chunks in ([raw], _split_1char(raw)):
            with self.subTest(chunked=len(chunks) > 1):
                p = OutputParser(thinking=True, tools=self._tools("get_weather"), stream_tools=True,
                                 call_format="gemma")
                evs = _collect(p, chunks)
                reasoning = "".join(e.text for e in evs if e.kind == "reasoning")
                content = "".join(e.text for e in evs if e.kind == "content")
                calls = [e.call for e in evs if e.kind == "tool_call"]
                self.assertEqual(reasoning, "Need weather.")
                self.assertEqual(content, "")
                self.assertEqual([(c.name, c.arguments) for c in calls], [("get_weather", {"city": "Paris"})])

    def test_leading_whitespace_before_thought_channel(self):
        raw = f"\n  \n<|channel>thought\nChecking.<channel|><|tool_call>call:get_weather{{city:{Q}Denver{Q}}}<tool_call|>"
        for chunks in ([raw], ["\n", "  \n", "<|channel>", "thought\n", "Checking.", "<channel|>",
                               f"<|tool_call>call:get_weather{{city:{Q}Denver{Q}}}<tool_call|>"], _split_1char(raw)):
            with self.subTest(n_chunks=len(chunks)):
                p = OutputParser(thinking=True, tools=self._tools("get_weather"), call_format="gemma")
                evs = _collect(p, chunks)
                reasoning = "".join(e.text for e in evs if e.kind == "reasoning")
                content = "".join(e.text for e in evs if e.kind == "content")
                calls = [e.call for e in evs if e.kind == "tool_call"]
                self.assertEqual(reasoning, "Checking.")
                self.assertEqual(content.strip(), "")
                self.assertNotIn("thought", content)
                self.assertEqual([(c.name, c.arguments) for c in calls], [("get_weather", {"city": "Denver"})])

    def test_mid_turn_thought_channel_and_split_channel_tag(self):
        raw = (
            "<|channel>thought\nInitial thought.<channel|>"
            "Checking now."
            "<|channel>thought\nSecond thought.<channel|>"
            f"<|tool_call>call:get_weather{{city:{Q}Tokyo{Q}}}<tool_call|>"
        )
        split_at_channel = [
            "<|channel>thought\nInitial thought.<channel|>",
            "Checking now.",
            "<|channel>",
            "thought\nSecond thought.<channel|>",
            f"<|tool_call>call:get_weather{{city:{Q}Tokyo{Q}}}<tool_call|>",
        ]
        for chunks in ([raw], split_at_channel, _split_1char(raw)):
            with self.subTest(n_chunks=len(chunks)):
                p = OutputParser(thinking=True, tools=self._tools("get_weather"), call_format="gemma")
                evs = _collect(p, chunks)
                reasoning = "".join(e.text for e in evs if e.kind == "reasoning")
                content = "".join(e.text for e in evs if e.kind == "content")
                calls = [e.call for e in evs if e.kind == "tool_call"]
                self.assertEqual(reasoning, "Initial thought.Second thought.")
                self.assertEqual(content, "Checking now.")
                self.assertEqual([(c.name, c.arguments) for c in calls], [("get_weather", {"city": "Tokyo"})])

    def test_tool_call_directly_inside_reasoning_without_channel_close(self):
        raw = f"<|channel>thought\nLet me call the tool directly.<|tool_call>call:get_weather{{city:{Q}Oslo{Q}}}<tool_call|>"
        split_tag = [
            "<|channel>thought\nLet me call the tool directly.<|tool_",
            f"call>call:get_weather{{city:{Q}Oslo{Q}}}<tool_call|>",
        ]
        for chunks in ([raw], split_tag, _split_1char(raw)):
            with self.subTest(n_chunks=len(chunks)):
                p = OutputParser(thinking=True, tools=self._tools("get_weather"), stream_tools=True,
                                 call_format="gemma")
                evs = _collect(p, chunks)
                reasoning = "".join(e.text for e in evs if e.kind == "reasoning")
                content = "".join(e.text for e in evs if e.kind == "content")
                calls = [e.call for e in evs if e.kind == "tool_call"]
                starts = [e.call for e in evs if e.kind == "tool_start"]
                self.assertEqual(reasoning, "Let me call the tool directly.")
                self.assertEqual(content, "")
                self.assertEqual([c.name for c in starts], ["get_weather"])
                self.assertEqual([(c.name, c.arguments) for c in calls], [("get_weather", {"city": "Oslo"})])

    def test_drifted_json_double_quoted_keys_and_values(self):
        body = 'call:write_note{"title:key": "a, b: {c} \\"quoted\\"", "count": 2, "ok": true}'
        call = parse_gemma_tool_call(body)
        self.assertEqual(call.name, "write_note")
        self.assertEqual(call.arguments, {"title:key": 'a, b: {c} "quoted"', "count": 2, "ok": True})

        raw = f'<|channel>thought\nOk.<channel|><|tool_call>{body}<tool_call|>'
        p = OutputParser(thinking=True, tools=self._tools("write_note"), call_format="gemma")
        evs = _collect(p, _split_1char(raw))
        calls = [e.call for e in evs if e.kind == "tool_call"]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].arguments, {"title:key": 'a, b: {c} "quoted"', "count": 2, "ok": True})

    def test_unterminated_tool_call_on_stop_vs_length(self):
        raw = f"<|channel>thought\nGo.<channel|><|tool_call>call:tools.get_weather{{city:{Q}Lima{Q}}}"
        # Natural stop recovers complete {...} call and resolves alias
        for chunks in ([raw], _split_1char(raw)):
            p = OutputParser(thinking=True, tools=self._tools("get_weather"), stream_tools=True,
                             call_format="gemma")
            evs = _collect(p, chunks, reason="stop")
            calls = [e.call for e in evs if e.kind == "tool_call"]
            tool_args = [e for e in evs if e.kind == "tool_args"]
            self.assertEqual([(c.name, c.arguments) for c in calls], [("get_weather", {"city": "Lima"})])
            self.assertEqual(len(tool_args), 1)
            self.assertEqual(json.loads(tool_args[0].text), {"city": "Lima"})

        # Truncated by max_tokens (reason="length"): non-streamed stays text, streamed stays unfinished (#211)
        p_len = OutputParser(thinking=True, tools=self._tools("get_weather"), stream_tools=False,
                             call_format="gemma")
        evs_len = _collect(p_len, _split_1char(raw), reason="length")
        self.assertEqual([e.call for e in evs_len if e.kind == "tool_call"], [])
        self.assertIn("call:tools.get_weather", "".join(e.text for e in evs_len if e.kind == "content"))

        p_len_stream = OutputParser(thinking=True, tools=self._tools("get_weather"), stream_tools=True,
                                    call_format="gemma")
        evs_len_stream = _collect(p_len_stream, _split_1char(raw), reason="length")
        self.assertEqual([e.call for e in evs_len_stream if e.kind == "tool_call"], [])

    def test_malformed_control_tokens_are_dropped(self):
        cases = [
            "<|channel>thought<tool_call|>",
            "<|channel>thought<channel|>Hello<turn|>",
            "Hi<|channel> there<channel|><turn|>",
            "Done<|channel>thought",
        ]
        expected = ["", "Hello", "Hi there", "Done"]
        for raw, exp in zip(cases, expected):
            for chunks in ([raw], _split_1char(raw)):
                with self.subTest(raw=raw, chunked=len(chunks) > 1):
                    p = OutputParser(thinking=True, tools=self._tools("get_weather"), call_format="gemma")
                    evs = _collect(p, chunks)
                    content = "".join(e.text for e in evs if e.kind == "content")
                    self.assertEqual(content, exp)
                    for tok in ("<|channel>", "<channel|>", "<tool_call|>", "<turn|>", "<|turn>"):
                        self.assertNotIn(tok, content)

    def test_http_gemma4_streamed_and_non_streamed_tool_calls(self):
        for stream in (False, True):
            with self.subTest(stream=stream):
                with tempfile.TemporaryDirectory() as d:
                    svc, tok = service("gemma4", Path(d))
                    ids, thinking, _ = svc.prepare(
                        [{"role": "user", "content": "Weather in Paris?"}], [TOOL["function"]], {}, 256
                    )
                    svc.engine = MockEngine(tok, reply(svc, ids, thinking), max_context=8192)
                    httpd = serve(svc, port=0)
                    conn = http.client.HTTPConnection("127.0.0.1", httpd.server_address[1], timeout=30)
                    try:
                        conn.request(
                            "POST",
                            "/v1/chat/completions",
                            json.dumps({
                                "messages": [{"role": "user", "content": "Weather in Paris?"}],
                                "tools": [TOOL],
                                "max_tokens": 256,
                                "stream": stream,
                            }),
                            {"Content-Type": "application/json"},
                        )
                        r = conn.getresponse()
                        status, body = r.status, r.read()
                    finally:
                        conn.close()
                        httpd.shutdown()
                        httpd.server_close()
                self.assertEqual(status, 200, body)
                if not stream:
                    choice = json.loads(body)["choices"][0]
                    self.assertEqual(choice["finish_reason"], "tool_calls", body)
                    (call,) = choice["message"]["tool_calls"]
                    self.assertEqual(
                        (call["function"]["name"], json.loads(call["function"]["arguments"])),
                        ("get_weather", {"city": "Paris"}),
                    )
                else:
                    chunks = [json.loads(line[6:]) for line in body.decode("utf-8").splitlines()
                              if line.startswith("data: {")]
                    deltas = [
                        d for c in chunks for ch in c.get("choices", [])
                        for d in (ch.get("delta") or {}).get("tool_calls") or []
                    ]
                    self.assertEqual(
                        {d["function"]["name"] for d in deltas if d.get("function", {}).get("name")},
                        {"get_weather"},
                    )
                    args = "".join(d.get("function", {}).get("arguments") or "" for d in deltas)
                    self.assertEqual(json.loads(args), {"city": "Paris"})
                    self.assertIn("tool_calls", [ch.get("finish_reason") for c in chunks for ch in c.get("choices", [])])


class ConversationCacheSpillGuardTests(unittest.TestCase):
    def test_disable_conversation_cache_spill_args_rewrites_all_forms(self):
        self.assertEqual(
            disable_conversation_cache_spill_args(["--model", "m.gguf", "--conversation-cache-mib", "auto"]),
            ["--model", "m.gguf", "--conversation-cache-mib", "0"],
        )
        self.assertEqual(
            disable_conversation_cache_spill_args(["--conversation-cache-mib", "4096", "--max-context", "8192"]),
            ["--conversation-cache-mib", "0", "--max-context", "8192"],
        )
        self.assertEqual(
            disable_conversation_cache_spill_args(["--model", "m.gguf", "--conversation-cache-mib=auto"]),
            ["--model", "m.gguf", "--conversation-cache-mib", "0"],
        )

    def test_parse_strata_pin_rejects_spill_and_allows_ram(self):
        ok = parse_strata_pin({"strata_pin": {"name": "sys", "resident": "ram"}})
        self.assertEqual(ok["resident"], "ram")
        for val in ("spill", "disk"):
            with self.subTest(resident=val):
                with self.assertRaisesRegex(ValueError, "disabled in this fork"):
                    parse_strata_pin({"strata_pin": {"name": "sys", "resident": val}})


if __name__ == "__main__":
    unittest.main()

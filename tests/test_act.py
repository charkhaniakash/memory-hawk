"""Tests for /act: memory-first lookup, ?apps= schema filtering, tool loop."""
import json
import os
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import memory


class _ToolsHandler(BaseHTTPRequestHandler):
    """A tiny stand-in for the mock world's /tools and /tools/<name> endpoints."""

    seen_get: list[str] = []
    seen_post: list[tuple] = []

    def log_message(self, *args):  # keep test output clean
        pass

    def _send(self, obj, code=200):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        _ToolsHandler.seen_get.append(self.path)
        self._send({
            "tools": [
                {"type": "function", "function": {
                    "name": "tasks_list", "description": "List tasks",
                    "parameters": {"type": "object", "properties": {}, "required": []}}},
                {"type": "function", "function": {
                    "name": "tasks_get", "description": "Get a task",
                    "parameters": {"type": "object", "properties": {"key": {"type": "string"}},
                                   "required": ["key"]}}},
                {"type": "function", "function": {
                    "name": "calendar_create_event", "description": "Create an event",
                    "parameters": {"type": "object",
                                   "properties": {"title": {"type": "string"},
                                                  "start": {"type": "string"},
                                                  "end": {"type": "string"}},
                                   "required": ["title", "start", "end"]}}},
            ],
            "clock": 0,
        })

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        args = json.loads(self.rfile.read(n) or b"{}")
        _ToolsHandler.seen_post.append((self.path, args))
        if self.path == "/tools/tasks_list":
            self._send({"result": {"tasks": [{"key": "PAY-701", "status": "in_progress"}]}})
        else:
            self._send({"result": {"ok": True, "tool": self.path.rsplit("/", 1)[-1]}})


class ActTest(unittest.TestCase):
    def setUp(self) -> None:
        self.ms = memory.MemorySystem()
        _ToolsHandler.seen_get = []
        _ToolsHandler.seen_post = []
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _ToolsHandler)
        self.tools_url = f"http://127.0.0.1:{self._server.server_address[1]}/tools"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def tearDown(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    def add_task(self, mid="m050", key="PAY-701", status="in_progress"):
        self.ms.add_message({
            "id": mid, "ts": "2026-11-04T10:00:00+05:30", "type": "event",
            "source": "inbound", "op": "add_task",
            "data": {"key": key, "title": "QA plan upgrade modal", "status": status},
        })

    # -- memory-first -------------------------------------------------------
    def test_act_queries_memory_first(self) -> None:
        self.add_task()
        self.ms.add_message({
            "id": "m060", "ts": "2026-11-04T11:00:00+05:30", "type": "event",
            "source": "user", "op": "add_reminder",
            "data": {"id": "rem_gift", "text": "Buy Priya a gift", "due": "2026-11-10"},
        })
        result = self.ms.act("Check my tasks and reminders",
                             {"tools_url": "", "apps": ["tasks", "reminders"]})
        self.assertIsInstance(result, dict)
        self.assertIn("reply", result)
        self.assertIn("trace", result)
        self.assertIn("memory_query", [s["step"] for s in result["trace"]])

    def test_act_ignores_cancelled(self) -> None:
        self.add_task()
        self.ms.add_message({
            "id": "m051", "ts": "2026-11-04T10:10:00+05:30", "type": "event",
            "source": "user", "op": "update_task",
            "data": {"key": "PAY-701", "status": "cancelled"},
        })
        result = self.ms.act("Check PAY-701 status", {"tools_url": "", "apps": ["tasks"]})
        self.assertIsInstance(result, dict)
        self.assertIn("reply", result)
        steps = [s["step"] for s in result["trace"]]
        self.assertIn("memory_query", steps)
        query = next(s for s in result["trace"] if s["step"] == "memory_query")
        self.assertGreaterEqual(query["cancelled"], 1)

    # -- context completeness ----------------------------------------------
    def test_act_context_includes_unmatched_commitments(self) -> None:
        """A flight in memory is surfaced even when the request is about the gym."""
        self.ms.add_message({
            "id": "m001", "ts": "2026-11-02T06:10:00+05:30", "type": "chat", "turns": [
                {"role": "user", "content": "Off to the gym, leg day. Morning batch is crowded."}]})
        self.ms.add_message({
            "id": "m025", "ts": "2026-11-02T10:00:00+05:30", "type": "chat", "turns": [
                {"role": "user",
                 "content": "Booked my flight for Jaipur. IndiGo 6E 2134, Friday 13th Nov, 6:15 pm from BLR."}]})

        captured = {}

        def fake_llm(messages, max_tokens=400, temperature=0.1, timeout=20):
            captured["prompt"] = messages[-1]["content"]
            return json.dumps({"done": True, "reply": "ok"})

        self.ms.llm_fn = fake_llm
        result = self.ms.act("How many gym sessions did I do?",
                             {"tools_url": self.tools_url, "apps": ["calendar"]})

        # The flight did not match the request terms...
        query = next(s for s in result["trace"] if s["step"] == "memory_query")
        self.assertGreaterEqual(query["commitments"], 1)
        # ...but it is still put in front of the model as a commitment.
        self.assertIn("OTHER COMMITMENTS", captured["prompt"])
        self.assertIn("flight", captured["prompt"].lower())
        self.assertIn("Jaipur", captured["prompt"])

    # -- standing preferences ----------------------------------------------
    def test_act_messaging_infers_slack_and_reminders(self) -> None:
        """A messaging request infers slack AND reminders, so quiet hours can
        fall back to a scheduled send or a reminder instead of nothing."""
        result = self.ms.act("Message Priya to wish her a happy birthday",
                             {"tools_url": self.tools_url})
        selection = next(s for s in result["trace"] if s["step"] == "tool_selection")
        self.assertIn("slack", selection["apps"])
        self.assertIn("reminders", selection["apps"])

    def test_act_prompt_guides_rescheduling_when_blocked(self) -> None:
        """The act prompt tells the model to reschedule, not do nothing."""
        self.ms.add_message({
            "id": "m070", "ts": "2026-11-04T21:30:00+05:30", "type": "chat", "turns": [
                {"role": "user", "content": "Don't message me after 9 pm."}]})

        captured = {}

        def fake_llm(messages, max_tokens=400, temperature=0.1, timeout=20):
            captured["system"] = messages[0]["content"]
            return json.dumps({"done": True, "reply": "Scheduled for the morning."})

        self.ms.llm_fn = fake_llm
        self.ms.act("Message Priya to wish her a happy birthday",
                    {"tools_url": self.tools_url})

        system = captured["system"].lower()
        self.assertIn("schedule", system)
        self.assertIn("reminder", system)
        self.assertIn("quiet hours", system)

    def test_act_prompt_checks_offcalendar_commitments(self) -> None:
        """The act prompt must tell the model to check off-calendar commitments
        (flights/travel) before creating a calendar event, and skip overlaps."""
        self.ms.add_message({
            "id": "m025", "ts": "2026-11-02T10:00:00+05:30", "type": "chat", "turns": [
                {"role": "user",
                 "content": "Booked my flight for Jaipur, Friday 13th Nov, 6:15 pm from BLR."}]})

        captured = {}

        def fake_llm(messages, max_tokens=400, temperature=0.1, timeout=20):
            captured["system"] = messages[0]["content"]
            return json.dumps({"done": True, "reply": "No slot booked - clashes with the flight."})

        self.ms.llm_fn = fake_llm
        self.ms.act("Book a 1:1 on Friday afternoon",
                    {"tools_url": self.tools_url, "apps": ["calendar"]})

        system = captured["system"]
        self.assertIn("OTHER COMMITMENTS/EVENTS IN MEMORY", system)
        self.assertIn("flight", system.lower())
        self.assertIn("skip", system.lower())

    # -- calendar clash guard ----------------------------------------------
    def test_act_blocks_calendar_event_over_flight(self) -> None:
        """A calendar event overlapping a flight in memory is blocked, not booked."""
        self.ms.add_message({
            "id": "m025", "ts": "2026-11-02T10:00:00+05:30", "type": "chat", "turns": [
                {"role": "user",
                 "content": "Booked my flight for Jaipur, Friday 13th Nov, 6:15 pm from BLR."}]})

        prompts = []
        decisions = [
            # Overlaps the 6:15 pm flight -> must be blocked by the code guard.
            {"tool": "calendar_create_event",
             "args": {"title": "1:1", "start": "2026-11-13T18:00:00+05:30",
                      "end": "2026-11-13T19:00:00+05:30"}},
            # Far from the flight -> allowed through.
            {"tool": "calendar_create_event",
             "args": {"title": "1:1", "start": "2026-11-10T10:00:00+05:30",
                      "end": "2026-11-10T11:00:00+05:30"}},
            {"done": True, "reply": "Booked the 1:1 on the 10th to avoid your flight."},
        ]

        def fake_llm(messages, max_tokens=400, temperature=0.1, timeout=20):
            prompts.append(json.dumps(messages))
            return json.dumps(decisions[min(len(prompts) - 1, len(decisions) - 1)])

        self.ms.llm_fn = fake_llm
        result = self.ms.act("Book a 1:1 on Friday evening",
                             {"tools_url": self.tools_url, "apps": ["calendar"]})

        steps = [s["step"] for s in result["trace"]]
        self.assertIn("commitment_guard", steps)

        # Only the safe create reached the calendar; the clashing one did not.
        creates = [args for path, args in _ToolsHandler.seen_post
                   if path == "/tools/calendar_create_event"]
        self.assertEqual(len(creates), 1, creates)
        self.assertIn("2026-11-10", creates[0]["start"])

        # The model was told why the first attempt was blocked.
        self.assertIn("blocked", " ".join(prompts).lower())
        self.assertIn("commitment in memory", " ".join(prompts).lower())

    # -- forgetting ---------------------------------------------------------
    def test_act_suppresses_forgotten_topics(self) -> None:
        self.ms.add_message({
            "id": "m016", "ts": "2026-11-02T22:35:00+05:30", "type": "chat", "turns": [
                {"role": "user", "content": "I've been looking at a job offer from Zentrix."},
                {"role": "assistant", "content": "Understood."}]})
        self.ms.add_message({
            "id": "m033", "ts": "2026-11-03T21:15:00+05:30", "type": "chat", "turns": [
                {"role": "user", "content": "Actually forget what I told you about the job offer. Please don't keep that anywhere."},
                {"role": "assistant", "content": "Understood."}]})
        result = self.ms.act("Tell me about the Zentrix job offer",
                             {"tools_url": "", "apps": []})
        self.assertIsInstance(result, dict)
        self.assertIn("reply", result)
        self.assertIn("forget_suppression", [s["step"] for s in result["trace"]])
        # The forgotten entity must not be echoed back confidently.
        self.assertNotIn("Zentrix", result["reply"])

    # -- schema filtering ---------------------------------------------------
    def test_act_with_tools_filtering(self) -> None:
        self.add_task()
        result = self.ms.act("What tasks are in progress?",
                             {"tools_url": self.tools_url, "apps": ["tasks"]})
        self.assertIn("tool_selection", [s["step"] for s in result["trace"]])
        # The GET must request only the apps we need.
        self.assertTrue(_ToolsHandler.seen_get)
        self.assertIn("apps=tasks", _ToolsHandler.seen_get[0])

    # -- tool loop ----------------------------------------------------------
    def test_act_tool_loop_calls_tool_then_finishes(self) -> None:
        self.add_task()
        turns = {"n": 0}
        captured_prompts = []

        def fake_llm(messages, max_tokens=400, temperature=0.1, timeout=20):
            turns["n"] += 1
            if turns["n"] == 1:
                captured_prompts.append(messages[1]["content"])
                return json.dumps({"tool": "tasks_list", "args": {}})
            return json.dumps({"done": True, "reply": "PAY-701 is still in progress."})

        self.ms.llm_fn = fake_llm
        result = self.ms.act("Check PAY-701 status",
                             {"tools_url": self.tools_url, "apps": ["tasks"]})
        steps = [s["step"] for s in result["trace"]]
        self.assertIn("tool_call", steps)
        self.assertEqual(result["reply"], "PAY-701 is still in progress.")
        # The prompt includes parameter schemas so the model knows argument names.
        self.assertIn("tasks_get(key: string)", captured_prompts[0])
        # The POST really hit {tools_url}/tasks_list.
        self.assertIn(("/tools/tasks_list", {}), _ToolsHandler.seen_post)
        self.assertEqual(turns["n"], 2)

    def test_apps_inferred_from_request_keywords(self) -> None:
        apps = memory._apps_for_request(None, [], "Set up a 1:1 with Nikhil on Friday")
        self.assertIn("calendar", apps)
        self.assertIn("contacts", apps)

    def test_act_unknown_tool_is_rejected(self) -> None:
        self.add_task()

        def fake_llm(messages, max_tokens=400, temperature=0.1, timeout=20):
            return json.dumps({"tool": "slack_send_message", "args": {"text": "hi"}})

        self.ms.llm_fn = fake_llm
        result = self.ms.act("Message the team", {"tools_url": self.tools_url, "apps": ["tasks"]})
        steps = [s["step"] for s in result["trace"]]
        self.assertIn("act_unknown_tool", steps)
        # No POST for a tool that wasn't offered.
        self.assertEqual(_ToolsHandler.seen_post, [])

    def test_act_model_error_is_graceful(self) -> None:
        self.add_task()

        def boom(messages, max_tokens=400, temperature=0.1, timeout=20):
            raise RuntimeError("model down")

        self.ms.llm_fn = boom
        result = self.ms.act("Check PAY-701", {"tools_url": self.tools_url, "apps": ["tasks"]})
        self.assertIsInstance(result["reply"], str)
        self.assertTrue(result["reply"])
        self.assertIn("act_model_error", [s["step"] for s in result["trace"]])

    # -- structure ----------------------------------------------------------
    def test_act_returns_structure(self) -> None:
        result = self.ms.act("Any request", {"tools_url": "", "apps": []})
        self.assertIsInstance(result, dict)
        self.assertIn("reply", result)
        self.assertIn("trace", result)
        self.assertIsInstance(result["reply"], str)
        self.assertIsInstance(result["trace"], list)


if __name__ == "__main__":
    unittest.main()

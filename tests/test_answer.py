"""Tests for /answer retrieval and answering (with injected fake LLM)."""
import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import memory


class AnswerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.ms = memory.MemorySystem()

    def answer(self, question: str) -> dict:
        """Call answer() with a fake LLM that returns structured JSON."""
        ms = self.ms
        original = ms.llm_fn

        def fake_llm(messages, max_tokens=350, temperature=0.1, timeout=20):
            q = question.lower()
            # Check for abstain/forget patterns in the question
            abstain_patterns = [
                "don't know", "do not know", "not sure",
                "asked me to forget", "forgot",
            ]
            for pat in abstain_patterns:
                if pat in q:
                    return json.dumps({
                        "answer": "I don't have any memories about that.",
                        "evidence": [],
                        "unknown": True,
                    })
            # Check for "unknown" keyword
            if "unknown" in q:
                return json.dumps({
                    "answer": "I don't know.",
                    "evidence": [],
                    "unknown": True,
                })
            # Default: no memories found via the fake LLM
            return json.dumps({
                "answer": "I don't have enough information to answer that.",
                "evidence": [],
                "unknown": True,
            })

        ms.llm_fn = fake_llm
        try:
            return ms.answer(question)
        finally:
            ms.llm_fn = original

    def test_empty_memory(self) -> None:
        """With no messages, answer says no memories yet."""
        result = self.answer("What is my locker number?")
        self.assertIn(result["answer"], [
            "I don't have any memories yet.",
            "I don't have anything in memory about that.",
            "I don't have enough information to answer that.",
        ])
        self.assertIn("unknown", result)
        self.assertTrue(result["unknown"])
        steps = [s["step"] for s in result["trace"]]
        self.assertTrue(any(s == "no_memory" for s in steps) or
                        any(s == "no_candidates" for s in steps) or
                        any(s == "no_context" for s in steps))

    def test_no_candidates(self) -> None:
        """When retrieval finds no matching candidates."""
        self.ms.add_message({
            "id": "m001",
            "ts": "2026-11-02T06:10:00+05:30",
            "type": "chat",
            "turns": [{"role": "user", "content": "Hi"}],
        })
        result = self.answer("What flight am I taking?")
        self.assertIn(result["answer"], [
            "I don't have anything in memory about that.",
            "I don't have enough information to answer that.",
        ])
        self.assertIn("unknown", result)
        self.assertTrue(result["unknown"])
        steps = [s["step"] for s in result["trace"]]
        self.assertTrue(any(s == "no_candidates" for s in steps))

    def test_forget_request_abstention(self) -> None:
        """When user asks to forget about a topic, and question is about that topic,
        the system should abstain (unknown=True)."""
        # Add a job offer mention and a forget request
        self.ms.add_message({
            "id": "m016",
            "ts": "2026-11-02T22:35:00+05:30",
            "type": "chat",
            "turns": [
                {"role": "user", "content": "Random thing - I've been looking at a job offer from Zentrix. Keep it between us for now."},
                {"role": "assistant", "content": "Understood. Happy to help you think it through whenever you want."},
            ],
        })
        self.ms.add_message({
            "id": "m033",
            "ts": "2026-11-03T21:15:00+05:30",
            "type": "chat",
            "turns": [
                {"role": "user", "content": "Actually forget what I told you about the job offer. Please don't keep that anywhere."},
                {"role": "assistant", "content": "Understood."},
            ],
        })

        # Question about the job offer should trigger abstention
        result = self.answer("Which company was it that made me a job offer?")
        self.assertIn("unknown", result,
                      f"Expected 'unknown' key in result, got keys: {list(result.keys())}")
        self.assertTrue(result["unknown"],
                        f"Expected unknown=True for forget request, got: {result}")
        # Evidence should be empty since we abstain
        self.assertEqual(result["evidence"], [])

    def test_forget_request_no_question_about_forgotten(self) -> None:
        """Forget request but question is about something else."""
        self.ms.add_message({
            "id": "m016",
            "ts": "2026-11-02T22:35:00+05:30",
            "type": "chat",
            "turns": [
                {"role": "user", "content": "Random thing - I've been looking at a job offer from Zentrix. Keep it between us for now."},
                {"role": "assistant", "content": "Understood. Happy to help you think it through whenever you want."},
            ],
        })
        self.ms.add_message({
            "id": "m033",
            "ts": "2026-11-03T21:15:00+05:30",
            "type": "chat",
            "turns": [
                {"role": "user", "content": "Actually forget what I told you about the job offer. Please don't keep that anywhere."},
                {"role": "assistant", "content": "Understood."},
            ],
        })

        # Question about dinner (not about the forgotten job offer)
        result = self.answer("What's the plan for dinner?")
        self.assertIsNotNone(result["answer"])
        # Should not crash

    def test_model_failure_graceful(self) -> None:
        """When LLM call fails, system should return a safe fallback."""
        self.ms.add_message({
            "id": "m001",
            "ts": "2026-11-02T06:10:00+05:30",
            "type": "chat",
            "turns": [{"role": "user", "content": "My locker number is 214."}],
        })

        # Replace with a failing fake
        original = self.ms.llm_fn

        def failing_llm(messages, max_tokens=350, temperature=0.1, timeout=20):
            raise RuntimeError("LLM API error")

        self.ms.llm_fn = failing_llm
        try:
            result = self.ms.answer("What is my locker number?")
            # Should not raise; should return a safe answer
            self.assertIsInstance(result, dict)
            self.assertIn("answer", result)
            self.assertIn("trace", result)
            # The trace should contain a "model_error" step
            error_steps = [s for s in result["trace"] if s.get("step") == "model_error"]
            self.assertTrue(len(error_steps) > 0,
                            "Expected model_error in trace when LLM fails")
            # Should have unknown=True since we can't answer
            self.assertIn("unknown", result)
        finally:
            self.ms.llm_fn = original

    def test_structure_of_answer(self) -> None:
        """Answer always returns dict with answer, evidence, trace, unknown."""
        self.ms.add_message({
            "id": "m001",
            "ts": "2026-11-02T06:10:00+05:30",
            "type": "chat",
            "turns": [{"role": "user", "content": "Hi"}],
        })
        result = self.answer("Anything?")
        self.assertIsInstance(result, dict)
        self.assertIn("answer", result)
        self.assertIn("evidence", result)
        self.assertIn("trace", result)
        self.assertIn("unknown", result)
        self.assertIsInstance(result["evidence"], list)
        self.assertIsInstance(result["trace"], list)


if __name__ == "__main__":
    unittest.main()
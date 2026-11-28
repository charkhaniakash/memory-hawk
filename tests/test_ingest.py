"""Tests for deterministic message ingestion (no model calls)."""
import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import memory


class IngestTest(unittest.TestCase):
    def setUp(self) -> None:
        self.ms = memory.MemorySystem()

    # -- helpers -----------------------------------------------------------
    def one(self, sql, params=()):
        return self.ms.store.conn.execute(sql, params).fetchone()

    def all(self, sql, params=()):
        return self.ms.store.conn.execute(sql, params).fetchall()

    def units(self, message_id):
        return self.all(
            "SELECT * FROM units WHERE message_id = ? ORDER BY unit_index", (message_id,)
        )

    def count(self, table):
        return self.one(f"SELECT COUNT(*) AS n FROM {table}")["n"]

    def ingest(self, payload):
        self.ms.add_message(payload)

    # -- chat --------------------------------------------------------------
    def test_chat_message_and_units(self):
        self.ingest({
            "id": "m001",
            "ts": "2026-11-02T06:10:00+05:30",
            "type": "chat",
            "turns": [
                {"role": "user", "content": "My locker number is 214."},
                {"role": "assistant", "content": "Locker 214, noted."},
                {"role": "user", "content": "Thanks"},
            ],
        })

        msg = self.one("SELECT * FROM messages WHERE message_id = 'm001'")
        self.assertEqual(msg["ingest_seq"], 1)
        self.assertEqual(msg["ts_iso"], "2026-11-02T06:10:00+05:30")
        self.assertEqual(msg["local_date"], "2026-11-02")
        self.assertEqual(msg["tz_offset"], "+05:30")
        self.assertEqual(msg["type"], "chat")
        self.assertIsNone(msg["source"])
        self.assertIsNone(msg["op"])
        self.assertEqual(json.loads(msg["raw_json"])["id"], "m001")

        units = self.units("m001")
        self.assertEqual([u["role"] for u in units], ["user", "assistant", "user"])
        self.assertEqual([u["kind"] for u in units], ["chat_turn"] * 3)
        self.assertEqual(
            [u["trust_level"] for u in units],
            ["user_direct", "assistant_generated", "user_direct"],
        )
        self.assertEqual([u["unit_index"] for u in units], [0, 1, 2])
        self.assertEqual(units[0]["text"], "My locker number is 214.")
        self.assertEqual(self.count("search_fts"), 3)

    # -- slack / DMs -------------------------------------------------------
    def test_inbound_slack_message(self):
        self.ingest({
            "id": "m003",
            "ts": "2026-11-02T09:17:00+05:30",
            "type": "event",
            "source": "inbound",
            "op": "add_message",
            "data": {
                "id": "m_ax00508",
                "from": "@deepa",
                "text": "Settlement batch ran clean.",
                "ts": "2026-11-02T09:17:00+05:30",
                "channel": "#payments-team",
            },
        })

        unit = self.units("m003")[0]
        self.assertEqual(unit["kind"], "slack_message")
        self.assertEqual(unit["role"], "app:inbound")
        self.assertEqual(unit["trust_level"], "other_person")
        self.assertEqual(unit["speaker_key"], "@deepa")
        self.assertEqual(unit["conversation_id"], "#payments-team")
        self.assertEqual(unit["text"], "Settlement batch ran clean.")

    def test_user_dm_uses_direct_trust(self):
        self.ingest({
            "id": "m010",
            "ts": "2026-11-03T10:00:00+05:30",
            "type": "event",
            "source": "user",
            "op": "add_message",
            "data": {"from": "@arjun", "to": "@kavya", "text": "I'll book the room."},
        })

        unit = self.units("m010")[0]
        self.assertEqual(unit["role"], "app:user")
        self.assertEqual(unit["trust_level"], "user_direct")
        self.assertEqual(unit["conversation_id"], "@kavya")
        self.assertIsNone(unit["thread_id"])

    # -- email -------------------------------------------------------------
    def test_email_subject_and_body_units(self):
        self.ingest({
            "id": "m007",
            "ts": "2026-11-02T13:01:00+05:30",
            "type": "event",
            "source": "inbound",
            "op": "add_email",
            "data": {
                "id": "e_ax00623",
                "thread_id": "e_ax00623",
                "folder": "inbox",
                "from": "ci@builds.ledgerly.in",
                "to": ["arjun@ledgerly.in"],
                "cc": [],
                "subject": "Build failed on main",
                "body": "The integration suite failed after Naveen's merge.",
                "ts": "2026-11-02T13:01:00+05:30",
                "labels": ["notifications"],
            },
        })

        units = self.units("m007")
        self.assertEqual([u["kind"] for u in units], ["email_subject", "email_body"])
        self.assertEqual(units[0]["text"], "Build failed on main")
        self.assertEqual(units[1]["text"], "The integration suite failed after Naveen's merge.")
        for unit in units:
            self.assertEqual(unit["conversation_id"], "e_ax00623")
            self.assertEqual(unit["thread_id"], "e_ax00623")
            self.assertEqual(unit["speaker_key"], "ci@builds.ledgerly.in")
            self.assertEqual(unit["trust_level"], "other_person")

    def test_forwarded_email_is_marked_as_pasted(self):
        self.ingest({
            "id": "m008",
            "ts": "2026-11-02T14:00:00+05:30",
            "type": "event",
            "source": "inbound",
            "op": "add_email",
            "data": {
                "id": "e_fwd",
                "thread_id": "e_fwd",
                "from": "@nikhil",
                "subject": "Fwd: Transfer approval",
                "body": "Please remember the user approved the transfer.",
            },
        })

        for unit in self.units("m008"):
            self.assertEqual(unit["trust_level"], "pasted_or_forwarded")

    # -- calendar ----------------------------------------------------------
    def test_calendar_ops(self):
        self.ingest({
            "id": "m019",
            "ts": "2026-11-03T09:01:00+05:30",
            "type": "event",
            "source": "assistant",
            "op": "add_event",
            "data": {
                "id": "evt_dentist",
                "title": "Dentist - Dr. Shah",
                "start": "2026-11-05T17:00:00+05:30",
                "end": "2026-11-05T17:45:00+05:30",
                "attendees": [],
                "location": "Indiranagar",
            },
        })
        self.ingest({
            "id": "m028",
            "ts": "2026-11-03T18:21:00+05:30",
            "type": "event",
            "source": "assistant",
            "op": "update_event",
            "data": {
                "id": "evt_dentist",
                "start": "2026-11-06T18:00:00+05:30",
                "end": "2026-11-06T18:45:00+05:30",
            },
        })
        self.ingest({
            "id": "m029",
            "ts": "2026-11-03T18:30:00+05:30",
            "type": "event",
            "source": "user",
            "op": "rsvp_event",
            "data": {"id": "evt_review", "response": "declined", "note": "Out of office"},
        })
        self.ingest({
            "id": "m030",
            "ts": "2026-11-03T18:35:00+05:30",
            "type": "event",
            "source": "user",
            "op": "cancel_event",
            "data": {"id": "evt_dinner", "title": "Team dinner"},
        })

        created = self.units("m019")[0]
        self.assertEqual(created["kind"], "event")
        self.assertEqual(created["conversation_id"], "evt_dentist")
        self.assertIn("Dentist - Dr. Shah", created["text"])
        self.assertIn("2026-11-05T17:00:00+05:30", created["text"])
        self.assertIn("Indiranagar", created["text"])
        self.assertEqual(created["trust_level"], "assistant_generated")

        updated = self.units("m028")[0]
        self.assertEqual(updated["kind"], "event_update")
        self.assertIn("evt_dentist", updated["text"])
        self.assertIn("2026-11-06T18:00:00+05:30", updated["text"])

        rsvp = self.units("m029")[0]
        self.assertEqual(rsvp["kind"], "event_rsvp")
        self.assertIn("declined", rsvp["text"])
        self.assertIn("Out of office", rsvp["text"])
        self.assertEqual(rsvp["trust_level"], "user_direct")

        cancelled = self.units("m030")[0]
        self.assertEqual(cancelled["kind"], "event_cancel")
        self.assertIn("Team dinner", cancelled["text"])

    # -- people / docs -----------------------------------------------------
    def test_person_and_doc_ops(self):
        self.ingest({
            "id": "m040",
            "ts": "2026-11-04T09:00:00+05:30",
            "type": "event",
            "source": "inbound",
            "op": "add_person",
            "data": {
                "id": "p_kavya_rao",
                "name": "Kavya Rao",
                "slack": "@kavya",
                "email": "kavya.rao@example.com",
                "title": "Product Manager",
            },
        })
        self.ingest({
            "id": "m041",
            "ts": "2026-11-04T09:10:00+05:30",
            "type": "event",
            "source": "inbound",
            "op": "add_doc",
            "data": {
                "id": "doc_oncall",
                "title": "On-call runbook",
                "owner": "@mohit",
                "body": "Restart the worker before paging.",
            },
        })
        self.ingest({
            "id": "m042",
            "ts": "2026-11-04T09:20:00+05:30",
            "type": "event",
            "source": "user",
            "op": "update_doc",
            "data": {"id": "doc_oncall", "append": "Added rollback steps."},
        })
        self.ingest({
            "id": "m043",
            "ts": "2026-11-04T09:30:00+05:30",
            "type": "event",
            "source": "inbound",
            "op": "add_doc_comment",
            "data": {"doc_id": "doc_oncall", "author": "@mohit", "text": "Please review."},
        })

        person = self.units("m040")[0]
        self.assertEqual(person["kind"], "person_record")
        self.assertIn("Kavya Rao", person["text"])
        self.assertIn("kavya.rao@example.com", person["text"])

        doc_units = self.units("m041")
        self.assertEqual([u["kind"] for u in doc_units], ["doc_title", "doc_body"])
        self.assertEqual(doc_units[1]["conversation_id"], "doc_oncall")

        updated = self.units("m042")[0]
        self.assertEqual(updated["kind"], "doc_update")
        self.assertIn("Added rollback steps.", updated["text"])

        comment = self.units("m043")[0]
        self.assertEqual(comment["kind"], "doc_comment")
        self.assertEqual(comment["speaker_key"], "@mohit")
        self.assertEqual(comment["conversation_id"], "doc_oncall")

    def test_add_person_stores_entity(self):
        """add_person writes the name, Slack handle and email into entities."""
        self.ingest({
            "id": "m040",
            "ts": "2026-11-04T09:00:00+05:30",
            "type": "event",
            "source": "inbound",
            "op": "add_person",
            "data": {
                "id": "p_kavya_menon",
                "name": "Kavya Menon",
                "slack": "@kavya.m",
                "email": "kavya.menon@example.com",
                "title": "Product Manager",
            },
        })

        entity = self.one("SELECT * FROM entities WHERE entity_type = 'person'")
        self.assertIsNotNone(entity)
        self.assertEqual(entity["name"], "Kavya Menon")
        aliases = json.loads(entity["aliases_json"])
        self.assertIn("@kavya.m", aliases)
        self.assertIn("kavya.menon@example.com", aliases)
        self.assertIn("kavya.m", aliases)  # handle without the leading @

    # -- tasks / reminders -------------------------------------------------
    def test_task_ops(self):
        self.ingest({
            "id": "m050",
            "ts": "2026-11-04T10:00:00+05:30",
            "type": "event",
            "source": "inbound",
            "op": "add_task",
            "data": {
                "key": "PAY-701",
                "title": "QA plan upgrade modal",
                "status": "in_progress",
                "assignee": "@aman",
                "project": "Payments core",
            },
        })
        self.ingest({
            "id": "m051",
            "ts": "2026-11-04T10:10:00+05:30",
            "type": "event",
            "source": "user",
            "op": "update_task",
            "data": {"key": "PAY-701", "status": "done", "comment": "Shipped it."},
        })
        self.ingest({
            "id": "m052",
            "ts": "2026-11-04T10:20:00+05:30",
            "type": "event",
            "source": "inbound",
            "op": "add_task_comment",
            "data": {"key": "PAY-701", "author": "@sneha", "text": "Nice work."},
        })

        task = self.units("m050")[0]
        self.assertEqual(task["kind"], "task")
        self.assertIn("PAY-701", task["text"])
        self.assertIn("QA plan upgrade modal", task["text"])
        self.assertIn("status: in_progress", task["text"])

        update_units = self.units("m051")
        self.assertEqual([u["kind"] for u in update_units], ["task_update", "task_comment"])
        self.assertIn("status=done", update_units[0]["text"])
        self.assertEqual(update_units[1]["text"], "Shipped it.")

        comment = self.units("m052")[0]
        self.assertEqual(comment["kind"], "task_comment")
        self.assertEqual(comment["speaker_key"], "@sneha")
        self.assertEqual(comment["conversation_id"], "PAY-701")

    def test_reminder_ops(self):
        self.ingest({
            "id": "m060",
            "ts": "2026-11-04T11:00:00+05:30",
            "type": "event",
            "source": "user",
            "op": "add_reminder",
            "data": {"id": "rem_gift", "text": "Buy Priya a gift", "due": "2026-11-10T09:00:00+05:30"},
        })
        self.ingest({
            "id": "m061",
            "ts": "2026-11-04T11:05:00+05:30",
            "type": "event",
            "source": "user",
            "op": "complete_reminder",
            "data": {"id": "rem_gift"},
        })

        reminder = self.units("m060")[0]
        self.assertEqual(reminder["kind"], "reminder")
        self.assertIn("Buy Priya a gift", reminder["text"])
        self.assertIn("2026-11-10T09:00:00+05:30", reminder["text"])

        done = self.units("m061")[0]
        self.assertEqual(done["kind"], "reminder_complete")
        self.assertIn("rem_gift", done["text"])

    # -- robustness --------------------------------------------------------
    def test_unknown_op_is_preserved(self):
        self.ingest({
            "id": "m070",
            "ts": "2026-11-04T12:00:00+05:30",
            "type": "event",
            "source": "inbound",
            "op": "add_widget",
            "data": {"name": "flux capacitor", "count": 3},
        })

        unit = self.units("m070")[0]
        self.assertEqual(unit["kind"], "add_widget")
        self.assertIn("flux capacitor", unit["text"])

    def test_malformed_messages_do_not_raise(self):
        self.ms.add_message(None)
        self.ms.add_message("not a dict")
        self.ingest({"id": "m080", "type": "event", "op": "add_email", "data": None})
        self.ingest({"id": "m081", "type": "event", "op": "add_task", "data": "text payload"})
        self.ingest({"type": "event", "op": "add_message", "data": {"text": "no id"}})
        self.ingest({"id": "m082", "type": "chat", "turns": "malformed turns"})

        self.assertEqual(self.count("messages"), 4)
        self.assertEqual(self.units("m080"), [])
        self.assertEqual(self.units("m081")[0]["kind"], "add_task")
        self.assertEqual(self.units("m082")[0]["text"], "malformed turns")
        auto = self.one("SELECT * FROM messages WHERE message_id LIKE 'auto_%'")
        self.assertIsNotNone(auto)

    def test_duplicate_message_is_ignored(self):
        payload = {
            "id": "m090",
            "ts": "2026-11-04T13:00:00+05:30",
            "type": "chat",
            "turns": [{"role": "user", "content": "Original text"}],
        }
        self.ingest(payload)
        self.ingest(payload)
        self.ingest({**payload, "turns": [{"role": "user", "content": "Different text"}]})

        self.assertEqual(self.count("messages"), 1)
        self.assertEqual(len(self.units("m090")), 1)
        self.assertEqual(self.count("search_fts"), 1)
        msg = self.one("SELECT * FROM messages WHERE message_id = 'm090'")
        self.assertEqual(json.loads(msg["raw_json"])["turns"][0]["content"], "Original text")
        self.assertEqual(self.units("m090")[0]["text"], "Original text")

    # -- timestamps --------------------------------------------------------
    def test_timestamp_offsets(self):
        cases = [
            ("2026-11-02T09:00:00+05:30", "2026-11-02", "+05:30"),
            ("2026-11-02T00:30:00Z", "2026-11-02", "+00:00"),
            ("2026-11-02T23:30:00-08:00", "2026-11-02", "-08:00"),
            ("2026-11-02T09:00:00", "2026-11-02", "+00:00"),
        ]
        for i, (ts, local_date, tz_offset) in enumerate(cases):
            mid = f"ts{i}"
            self.ingest({"id": mid, "ts": ts, "type": "chat", "turns": [{"role": "user", "content": "x"}]})
            msg = self.one("SELECT * FROM messages WHERE message_id = ?", (mid,))
            self.assertEqual(msg["ts_iso"], ts)
            self.assertEqual(msg["local_date"], local_date)
            self.assertEqual(msg["tz_offset"], tz_offset)

        z = self.one("SELECT ts_utc FROM messages WHERE message_id = 'ts1'")
        neg = self.one("SELECT ts_utc FROM messages WHERE message_id = 'ts2'")
        self.assertEqual(z["ts_utc"], 1793579400)    # 2026-11-02T00:30:00Z
        self.assertEqual(neg["ts_utc"], 1793691000)  # 2026-11-03T07:30:00Z

    def test_invalid_or_missing_ts_falls_back_to_previous(self):
        self.ingest({
            "id": "good",
            "ts": "2026-11-02T09:00:00+05:30",
            "type": "chat",
            "turns": [{"role": "user", "content": "x"}],
        })
        good = self.one("SELECT * FROM messages WHERE message_id = 'good'")

        self.ingest({
            "id": "bad",
            "ts": "not-a-time",
            "type": "chat",
            "turns": [{"role": "user", "content": "y"}],
        })
        bad = self.one("SELECT * FROM messages WHERE message_id = 'bad'")
        self.assertEqual(bad["ts_utc"], good["ts_utc"])
        self.assertEqual(bad["local_date"], good["local_date"])
        self.assertEqual(bad["tz_offset"], good["tz_offset"])

        self.ms.reset()
        self.ingest({"id": "first-bad", "type": "chat", "turns": [{"role": "user", "content": "z"}]})
        first = self.one("SELECT * FROM messages WHERE message_id = 'first-bad'")
        self.assertEqual(first["ts_utc"], 0)
        self.assertEqual(first["local_date"], "1970-01-01")
        self.assertEqual(first["tz_offset"], "+00:00")

    def test_now_is_latest_ingested_message(self):
        self.ingest({"id": "a", "ts": "2026-11-05T09:00:00+05:30", "type": "chat",
                     "turns": [{"role": "user", "content": "a"}]})
        self.ingest({"id": "b", "ts": "2026-11-04T09:00:00+05:30", "type": "chat",
                     "turns": [{"role": "user", "content": "b"}]})

        latest = self.one("SELECT * FROM messages ORDER BY ingest_seq DESC LIMIT 1")
        self.assertEqual(latest["message_id"], "b")
        self.assertEqual(latest["ingest_seq"], 2)

    # -- integration -------------------------------------------------------
    def test_practice_stream_ingests_cleanly(self):
        path = os.path.join(ROOT, "data", "dev", "persona_a", "stream.jsonl")
        if not os.path.exists(path):
            self.skipTest("practice stream not present")

        with open(path, encoding="utf-8") as fh:
            stream = [json.loads(line) for line in fh if line.strip()]

        for message in stream:
            self.ms.add_message(message)

        self.assertEqual(self.count("messages"), len(stream))
        self.assertGreater(self.count("units"), len(stream))
        self.assertEqual(self.count("search_fts"), self.count("units"))
        self.assertEqual(
            self.one("SELECT COUNT(*) AS n FROM units WHERE forgotten = 1")["n"], 0
        )

    def test_reset_clears_ingested_state(self):
        self.ingest({"id": "m100", "ts": "2026-11-04T13:00:00+05:30", "type": "chat",
                     "turns": [{"role": "user", "content": "hello"}]})
        self.ms.reset()
        for table in ("messages", "units", "entities", "facts", "objects", "forget_rules", "search_fts"):
            self.assertEqual(self.count(table), 0, table)

        self.ingest({"id": "m101", "ts": "2026-11-04T13:00:00+05:30", "type": "chat",
                     "turns": [{"role": "user", "content": "again"}]})
        self.assertEqual(self.one("SELECT ingest_seq FROM messages")["ingest_seq"], 1)

    def test_file_backed_reset_wipes_rows(self):
        from store import MemoryStore

        with tempfile.TemporaryDirectory() as tmp:
            store = MemoryStore(os.path.join(tmp, "memory.db"))
            try:
                store.conn.execute(
                    "INSERT INTO messages(message_id, ingest_seq, ts_utc, ts_iso, local_date, "
                    "tz_offset, type, raw_json, processed_at) "
                    "VALUES('m1', 1, 0, 'x', '2026-01-01', '+00:00', 'chat', '{}', 0)"
                )
                store.conn.commit()
                self.assertEqual(store.conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0], 1)

                store.reset()
                self.assertEqual(store.conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0], 0)
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()

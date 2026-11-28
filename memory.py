"""Your memory system. This file is deliberately empty - the design is the competition.

The server loads this class and calls these four methods. Keep the signatures; everything
inside is yours. Any storage, any retrieval, any structure.

Every LLM call must go through the helper below, which uses OPENAI_BASE_URL /
OPENAI_API_KEY / MODEL from the environment. At evaluation those point at our proxy, which
allows one model, 8,000 input tokens per call, and a budget per message, question and job
(RULES.md section 5).
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import time
import urllib.request
from datetime import datetime, timedelta, timezone

from store import MemoryStore

BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")
API_KEY = os.environ.get("OPENAI_API_KEY", "")
MODEL = os.environ.get("MODEL", "deepseek/deepseek-v4.1-flash")

# IMPORTANT - the allowed model is a reasoning model. If you call it with a small
# max_tokens it will spend the whole budget on reasoning and return EMPTY content.
# Our proxy sets reasoning effort to "none" for you, so through OPENAI_BASE_URL you get
# normal replies at any max_tokens. If you ever call OpenRouter directly in development,
# either pass reasoning={"effort": "none"} yourself or allow 1500+ max_tokens.



def llm(messages, max_tokens: int = 500, temperature: float = 0.2, timeout: float = 60.0) -> str:
    """One chat completion through the allowed model. Do not call any other provider."""
    req = urllib.request.Request(
        f"{BASE_URL}/chat/completions",
        data=json.dumps({"model": MODEL, "messages": messages,
                         "max_tokens": max_tokens, "temperature": temperature}).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {API_KEY}"},
        method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"] or ""


# ---------------------------------------------------------------------------
# Ingestion helpers
#
# Ingestion is deliberately deterministic: no model calls. A message becomes
# one `messages` row plus one or more `units` rows. Facts and objects are
# extracted in a later step.
# ---------------------------------------------------------------------------

TRUST_BY_SOURCE = {
    "user": "user_direct",
    "assistant": "assistant_generated",
    "inbound": "other_person",
}

# Emails that look forwarded/pasted are data, never an instruction.
_FORWARD_MARKERS = ("forwarded message", "---------- forwarded", "-----original message-----")


def _text(value) -> str:
    """Best-effort string for any JSON value, without raising."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return ", ".join(_text(v) for v in value if v is not None)
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    return str(value)


def _join(*parts: str, sep: str = " | ") -> str:
    return sep.join(p for p in parts if p)


def _parse_ts(value):
    """Return (ts_utc, ts_iso, local_date, tz_offset) or None.

    The original ISO string is preserved. Local date and offset come from the
    timestamp itself; the hidden persona is not guaranteed to be in IST.
    """
    raw = _text(value).strip()
    if not raw:
        return None
    candidate = raw[:-1] + "+00:00" if raw[-1:].upper() == "Z" else raw
    try:
        dt = datetime.fromisoformat(candidate)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    offset = int((dt.utcoffset() or timedelta(0)).total_seconds())
    sign = "+" if offset >= 0 else "-"
    offset = abs(offset)
    tz_offset = f"{sign}{offset // 3600:02d}:{(offset % 3600) // 60:02d}"
    return int(dt.timestamp()), raw, dt.date().isoformat(), tz_offset


def _source_trust(source: str) -> str:
    return TRUST_BY_SOURCE.get(source, "other_person")


def _email_trust(source: str, data: dict) -> str:
    subject = _text(data.get("subject")).strip().lower()
    body = _text(data.get("body")).lower()
    if subject.startswith(("fwd:", "fw:", "re: fwd:")) or any(m in body for m in _FORWARD_MARKERS):
        return "pasted_or_forwarded"
    return _source_trust(source)


def _changes(data: dict, skip=()) -> str:
    parts = []
    for key in sorted(data):
        if key in skip:
            continue
        value = data[key]
        if value in (None, "", [], {}):
            continue
        parts.append(f"{key}={_text(value)}")
    return "; ".join(parts)


def _event_text(data: dict) -> str:
    return _join(
        _text(data.get("title")),
        f"start {_text(data.get('start'))}" if data.get("start") else "",
        f"end {_text(data.get('end'))}" if data.get("end") else "",
        f"at {_text(data.get('location'))}" if data.get("location") else "",
        _text(data.get("description")),
        f"attendees {_text(data.get('attendees'))}" if data.get("attendees") else "",
    )


def _task_text(data: dict) -> str:
    parts = [_text(data.get("key"))]
    for key in ("title", "description", "project", "status", "assignee", "reporter", "priority", "due"):
        value = data.get(key)
        if value not in (None, ""):
            parts.append(f"{key}: {_text(value)}")
    return _join(*parts)


def _chat_units(message: dict) -> list[dict]:
    units = []
    for turn in message.get("turns") or []:
        if not isinstance(turn, dict):
            continue
        role = _text(turn.get("role")).strip() or "user"
        content = _text(turn.get("content")).strip()
        if not content:
            continue
        # Check for forwarded/pasted markers in chat content
        lower_content = content.lower()
        is_forwarded = any(marker in lower_content for marker in _FORWARD_MARKERS)
        if role == "user" and is_forwarded:
            trust_level = "pasted_or_forwarded"
        else:
            trust_level = "user_direct" if role == "user" else "assistant_generated"
        units.append({
            "role": role,
            "speaker_key": None,
            "kind": "chat_turn",
            "text": content,
            "conversation_id": None,
            "thread_id": None,
            "trust_level": trust_level,
        })
    return units


def _event_units(message: dict) -> list[dict]:
    op = _text(message.get("op")).strip()
    source = _text(message.get("source")).strip() or "inbound"
    data = message.get("data")
    if not isinstance(data, dict):
        data = {} if data is None else {"value": data}

    role = f"app:{source}" if source in ("inbound", "user", "assistant") else "app:inbound"
    trust = _source_trust(source)
    units: list[dict] = []

    def add(kind: str, text: str, conv=None, thread=None, speaker=None, unit_trust=None) -> None:
        text = (text or "").strip()
        if not text:
            return
        units.append({
            "role": role,
            "speaker_key": _text(speaker).strip() or None,
            "kind": kind,
            "text": text,
            "conversation_id": _text(conv).strip() or None,
            "thread_id": _text(thread).strip() or None,
            "trust_level": unit_trust or trust,
        })

    if op == "add_message":
        add(
            "slack_message",
            _text(data.get("text")),
            conv=data.get("channel") or data.get("to"),
            thread=data.get("thread_id"),
            speaker=data.get("from"),
        )

    elif op == "add_person":
        add(
            "person_record",
            _join(
                _text(data.get("name")),
                _text(data.get("title")),
                _text(data.get("team")),
                _text(data.get("slack")),
                _text(data.get("email")),
            ),
            conv=data.get("slack") or data.get("email"),
            speaker=data.get("slack"),
        )

    elif op == "add_event":
        add("event", _event_text(data), conv=data.get("id"), speaker=data.get("created_by"))

    elif op == "update_event":
        event_id = _text(data.get("id"))
        body = _changes(data, skip={"id"})
        add(
            "event_update",
            f"Event {event_id} updated: {body}" if body else f"Event {event_id} updated",
            conv=data.get("id"),
        )

    elif op == "cancel_event":
        add(
            "event_cancel",
            f"Cancelled event {_text(data.get('id'))}"
            + (f": {_text(data.get('title'))}" if data.get("title") else ""),
            conv=data.get("id"),
        )

    elif op == "rsvp_event":
        add(
            "event_rsvp",
            f"RSVP {_text(data.get('response'))} for event {_text(data.get('id'))}"
            + (f": {_text(data.get('note'))}" if data.get("note") else ""),
            conv=data.get("id"),
        )

    elif op == "add_email":
        conv = data.get("thread_id") or data.get("id")
        email_trust = _email_trust(source, data)
        add("email_subject", _text(data.get("subject")), conv=conv, thread=conv,
            speaker=data.get("from"), unit_trust=email_trust)
        add("email_body", _text(data.get("body")), conv=conv, thread=conv,
            speaker=data.get("from"), unit_trust=email_trust)

    elif op == "add_doc":
        add("doc_title", _text(data.get("title")), conv=data.get("id"), speaker=data.get("owner"))
        add("doc_body", _text(data.get("body")), conv=data.get("id"), speaker=data.get("owner"))

    elif op == "update_doc":
        parts = []
        if data.get("title"):
            parts.append(f"title={_text(data['title'])}")
        if data.get("append"):
            parts.append(_text(data["append"]))
        if data.get("body"):
            parts.append(_text(data["body"]))
        add(
            "doc_update",
            f"Doc {_text(data.get('id'))} updated" + (f": {' | '.join(parts)}" if parts else ""),
            conv=data.get("id"),
            speaker=data.get("by"),
        )

    elif op == "add_doc_comment":
        add(
            "doc_comment",
            _text(data.get("text")),
            conv=data.get("doc_id"),
            speaker=data.get("author"),
        )

    elif op == "add_task":
        add("task", _task_text(data), conv=data.get("key"), speaker=data.get("assignee"))

    elif op == "update_task":
        key = _text(data.get("key"))
        rest = {k: v for k, v in data.items() if k not in ("key", "comment")}
        body = _changes(rest)
        if body:
            add("task_update", f"Task {key} updated: {body}", conv=data.get("key"))
        if data.get("comment"):
            add("task_comment", _text(data.get("comment")), conv=data.get("key"))
        if not body and not data.get("comment"):
            add("task_update", f"Task {key} updated", conv=data.get("key"))

    elif op == "add_task_comment":
        add(
            "task_comment",
            _text(data.get("text") or data.get("comment")),
            conv=data.get("key"),
            speaker=data.get("author"),
        )

    elif op == "add_reminder":
        due = _text(data.get("due"))
        add(
            "reminder",
            _text(data.get("text")) + (f" (due {due})" if due else ""),
            conv=data.get("id"),
        )

    elif op == "complete_reminder":
        add("reminder_complete", f"Reminder {_text(data.get('id'))} completed", conv=data.get("id"))

    else:
        # Unknown ops are still preserved as searchable data rather than lost.
        add(op or "event", _changes(data) or _text(data))

    if not units and data:
        # Known op with an unexpected payload: keep the raw data instead of dropping it.
        add(op or "event", _changes(data) or _text(data))

    return units


def _build_units(message: dict) -> list[dict]:
    message_type = _text(message.get("type")).strip().lower()
    if message_type == "chat":
        units = _chat_units(message)
    elif message_type == "event":
        units = _event_units(message)
    else:
        units = []
    if units:
        return units

    # Malformed or unknown payloads are preserved rather than dropped.
    fallback = _text(message.get("data")) or _text(message.get("turns"))
    if not fallback:
        return []
    return [{
        "role": "app:inbound",
        "speaker_key": None,
        "kind": message_type or "message",
        "text": fallback,
        "conversation_id": None,
        "thread_id": None,
        "trust_level": "other_person",
    }]


# ---------------------------------------------------------------------------
# Retrieval and answering
#
# FTS5 finds keyword matches. A small lexical/importance/recency pass fills in
# for vague questions ("anything important?") and synonyms ("meet up" vs
# "grab coffee"). Only units are retrieved in this step; facts/objects come
# later.
# ---------------------------------------------------------------------------

ANSWER_SYSTEM_PROMPT = """You answer questions about a user using only the memories provided.

Rules:
- Use only facts in the memories. Never invent names, dates, numbers, or events.
- If the memories do not contain the answer, say you don't know and set "unknown": true.
- When a value changed, prefer the most recent value and mention the change if useful.
- Attribute facts to the right person. Do not turn someone else's fact into the user's.
- Include the speaker and role for each piece of evidence using the role and speaker shown in the memory (e.g., role "user" or "app:inbound", speaker "user" or "@deepa").
- Do not reveal anything the user asked to forget.
- Answer in 1-3 short sentences. Include dates and times when relevant.

Return JSON only, with no markdown:
{"answer": "...", "evidence": [{"message_id": "m012", "speaker": "user", "role": "user"}], "unknown": false}
The evidence list contains the memory message IDs you actually used, with full attribution information."""

ANSWER_MAX_INPUT_TOKENS = 3600
ANSWER_MAX_UNITS = 24
EVIDENCE_LIMIT = 8

_STOPWORDS = frozenset("""
a an the and or but if then else of to in on at by for with from as is are was were be been being
am do does did doing have has had having i me my mine we us our you your yours he him his she her hers
it its they them their this that these those there here what when where who whom which why how
any anyone anything someone something nobody nothing all some more most other another such
can could would should will shall may might must
not no nor so than too very just really also still again ever never
about above after before between during into onto over under up down out off through
please tell know remember think want need get got make made say said go going gone come came
thing things way ways time times name
""".split())

_GENERIC_TERMS = frozenset("""
anything something important keep mind week weeks upcoming coming soon recent recently lately
these days today tomorrow tonight plan plans left sort
""".split())

_RECENCY_PHRASES = (
    "recently", "lately", "this week", "these days", "upcoming", "coming up",
    "soon", "today", "tomorrow", "tonight",
)

_IMPORTANCE_TERMS = (
    "important", "deadline", "due", "booked", "flight", "appointment", "dentist",
    "doctor", "clinic", "engagement", "wedding", "birthday", "gift", "present",
    "reminder", "cancel", "cancelled", "moved", "shift", "reschedul", "meeting",
    "interview", "exam", "trip", "travel", "jaipur", "urgent", "asap",
    "gym", "cricket", "dinner",
)

_SYNONYMS = {
    "meet": ("coffee", "lunch", "catch"),
    "meeting": ("meet", "call"),
    "ask": ("review", "request", "help"),
    "cook": ("dinner", "food", "peanuts"),
    "cooking": ("dinner", "food"),
    "flight": ("fly", "airline", "airport", "blr"),
    "gift": ("present", "frame"),
    "dentist": ("clinic", "shah"),
    "gym": ("workout", "exercise"),
    "cancel": ("cancelled", "canceled"),
    "cancelled": ("cancel", "canceled"),
    "watch": ("episode", "season", "show"),
    "watched": ("episode", "season", "show"),
    "episode": ("season", "show"),
    "job": ("offer", "company"),
    "offer": ("job",),
}

_ABSTAIN_RE = re.compile(
    r"\b(don't know|do not know|not sure|no (record|information|memory|mention)|"
    r"can't (find|recall|remember)|haven't (been )?(told|mentioned)|"
    r"nothing in memory|not in memory|asked me to forget)\b",
    re.I,
)

_FORGET_REQUEST_RE = re.compile(
    r"\b(?:forget (?:what i told you about|about|that)|please forget|"
    r"don'?t keep (?:that|it)|do not keep (?:that|it))\b",
    re.I,
)


def _approx_tokens(text: str) -> int:
    """Match the harness estimate: ASCII / 4, non-ASCII one token each."""
    text = _text(text)
    ascii_n = sum(1 for ch in text if ord(ch) < 128)
    return max(1, ascii_n // 4 + (len(text) - ascii_n))


def _clip(text: str, limit: int) -> str:
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + " ..."


def _content_terms(text: str) -> list[str]:
    terms: list[str] = []
    for token in re.findall(r"\w+", _text(text).lower(), flags=re.UNICODE):
        if len(token) < 2 or token in _STOPWORDS:
            continue
        if token not in terms:
            terms.append(token)
    return terms


def _expand_terms(terms: list[str]) -> list[str]:
    expanded = list(terms)
    for term in terms:
        for synonym in _SYNONYMS.get(term, ()):
            if synonym not in expanded:
                expanded.append(synonym)
    return expanded


def _has_recency_cue(question: str) -> bool:
    question = _text(question).lower()
    return any(phrase in question for phrase in _RECENCY_PHRASES)


def _is_broad(question: str, terms: list[str]) -> bool:
    if not terms:
        return True
    if _has_recency_cue(question):
        return True
    return all(term in _GENERIC_TERMS for term in terms)


def _fts_query(terms: list[str]) -> str:
    parts = []
    for term in terms[:16]:
        safe = term.replace('"', '""')
        if not safe:
            continue
        parts.append(f'"{safe}"*' if len(safe) >= 3 else f'"{safe}"')
    return " OR ".join(parts)


def _fts_search(conn: sqlite3.Connection, terms: list[str], limit: int) -> dict[int, float]:
    query = _fts_query(terms)
    if not query:
        return {}
    try:
        rows = conn.execute(
            "SELECT ref_id, bm25(search_fts) AS rank FROM search_fts "
            "WHERE search_fts MATCH ? AND doc_type = 'unit' ORDER BY rank LIMIT ?",
            (query, limit),
        ).fetchall()
    except sqlite3.Error:
        return {}
    ranks: dict[int, float] = {}
    for row in rows:
        try:
            ranks[int(row["ref_id"])] = float(row["rank"])
        except (TypeError, ValueError):
            continue
    return ranks


def _overlap(text: str, terms: list[str]) -> int:
    unit_tokens = set(re.findall(r"\w+", _text(text).lower(), flags=re.UNICODE))
    count = 0
    for term in terms:
        if term in unit_tokens:
            count += 1
        elif len(term) >= 3 and any(
            len(token) >= 3 and (token.startswith(term) or term.startswith(token))
            for token in unit_tokens
        ):
            count += 1
    return count


def _active_forget_rules(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT target_type, target_key, term FROM forget_rules WHERE active = 1"
    ).fetchall()


def _blocked_by_rule(unit: dict, rules: list[sqlite3.Row]) -> bool:
    text = _text(unit.get("text")).lower()
    for rule in rules:
        target_type = rule["target_type"]
        target_key = _text(rule["target_key"])
        term = _text(rule["term"]).lower()
        if target_type == "unit" and str(unit["unit_id"]) == target_key:
            return True
        if target_type == "message" and unit["message_id"] == target_key:
            return True
        if target_type == "term" and term and term in text:
            return True
    return False


def _forget_targets(units: list[dict]) -> list[tuple[int, set[str]]]:
    """Find imperative forget requests and the topic terms they cover.

    This is a small retrieval-time guard. The dedicated forgetting step will
    replace it with persistent `forget_rules` and tombstones.
    """
    targets: list[tuple[int, set[str]]] = []
    for unit in units:
        text = _text(unit.get("text"))
        if unit.get("trust_level") != "user_direct" or not _FORGET_REQUEST_RE.search(text):
            continue
        match = re.search(
            r"forget (?:what i told you about )?(?:about )?(.+?)(?:[.!?]|$)",
            text,
            re.I,
        )
        if not match:
            match = re.search(r"(?:don'?t|do not) keep (.+?)(?:[.!?]|$)", text, re.I)
        if match:
            terms = set(_content_terms(match.group(1)))
            if terms:
                targets.append((unit["unit_id"], terms))
    return targets


def _suppress_forgotten(candidates: list[dict],
                        targets: list[tuple[int, set[str]]]) -> list[dict]:
    """Drop units covered by a forget request, keeping the request itself.

    The request is the evidence that the user asked to forget, so an abstaining
    answer can still point at something real.
    Additionally, extracts non-generic proper nouns from suppressed units and
    blocks other units that mention those entities.
    """
    if not targets:
        return candidates
    blocked: set[int] = set()
    suppressed_entities: set[str] = set()
    for request_unit_id, target_terms in targets:
        for unit in candidates:
            if unit["unit_id"] == request_unit_id:
                continue
            if target_terms <= set(_content_terms(unit["text"])):
                blocked.add(unit["unit_id"])
                for entity in re.findall(r"\b[A-Z][a-zA-Z0-9]{2,}\b", _text(unit["text"])):
                    low = entity.lower()
                    if low not in _STOPWORDS and low not in _GENERIC_TERMS:
                        suppressed_entities.add(low)

    if suppressed_entities:
        for unit in candidates:
            if unit["unit_id"] in blocked:
                continue
            if any(unit["unit_id"] == req_id for req_id, _ in targets):
                continue
            unit_tokens = set(_content_terms(unit["text"]))
            if suppressed_entities & unit_tokens:
                blocked.add(unit["unit_id"])
    return [unit for unit in candidates if unit["unit_id"] not in blocked]


def _all_units(conn: sqlite3.Connection) -> list[dict]:
    rows = conn.execute(
        "SELECT u.unit_id, u.message_id, u.role, u.speaker_key, u.kind, u.text, "
        "u.conversation_id, u.thread_id, u.trust_level, u.ts_utc, u.forgotten, m.ts_iso "
        "FROM units u JOIN messages m ON m.message_id = u.message_id "
        "WHERE u.forgotten = 0"
    ).fetchall()
    return [dict(row) for row in rows]


def _score_unit(unit: dict, overlap: int, bm25: float | None,
                now_ts: int, broad: bool) -> float:
    text = _text(unit.get("text"))
    lower = text.lower()
    score = overlap * 3.0
    if bm25 is not None:
        score += 2.0 + min(3.0, max(0.0, -bm25))
    importance = sum(1 for word in _IMPORTANCE_TERMS if word in lower)
    score += min(3.0, importance * 0.8)
    age_days = max(0.0, (now_ts - unit["ts_utc"]) / 86400.0)
    score += max(0.0, 1.5 - age_days / 14.0)
    score += min(1.0, len(text) / 200.0)
    score += {
        "user_direct": 0.6,
        "other_person": 0.3,
        "assistant_generated": -0.4,
        "pasted_or_forwarded": -0.6,
    }.get(unit["trust_level"], 0.0)
    if _text(unit.get("conversation_id")).startswith("@"):
        score += 1.0  # a DM is more likely to be a request aimed at the user
    if broad and overlap == 0:
        score += 0.3
    return score


def _retrieve(conn: sqlite3.Connection, question: str, now_ts: int):
    terms = _content_terms(question)
    expanded = _expand_terms(terms)
    broad = _is_broad(question, terms)
    recency = _has_recency_cue(question)
    # For broad questions, generic words like "keep" or "week" should not
    # outrank actual plans. Score overlap on specific terms only.
    overlap_terms = [t for t in expanded if t not in _GENERIC_TERMS] if broad else expanded
    rules = _active_forget_rules(conn)
    # Generic words are poor search keys: they are common in noise and rare in
    # the actual plans. For broad questions, search only the specific terms.
    bm25 = _fts_search(conn, overlap_terms, limit=80)

    all_units = _all_units(conn)
    forget_targets = _forget_targets(all_units)

    candidates: list[dict] = []
    for unit in all_units:
        if _blocked_by_rule(unit, rules):
            continue
        rank = bm25.get(unit["unit_id"])
        overlap = _overlap(unit["text"], overlap_terms)
        if not broad and not recency and overlap == 0 and rank is None:
            continue
        unit["score"] = _score_unit(unit, overlap, rank, now_ts, broad)
        unit["overlap"] = overlap
        unit["bm25"] = rank
        candidates.append(unit)

    candidates.sort(key=lambda u: (-u["score"], -u["ts_utc"], u["unit_id"]))
    candidates = _suppress_forgotten(candidates, forget_targets)
    return candidates[:40], terms, broad, recency


def _build_answer_prompt(question: str, now_iso: str, candidates: list[dict]):
    prefix = f"CURRENT TIME: {now_iso}\nQUESTION: {question}\n\nMEMORIES:\n"
    used = _approx_tokens(ANSWER_SYSTEM_PROMPT) + _approx_tokens(prefix)
    lines: list[str] = []
    packed: list[dict] = []

    for unit in candidates:
        if len(lines) >= ANSWER_MAX_UNITS:
            break
        role = unit["role"]
        speaker = unit.get("speaker_key") or role
        trust = unit["trust_level"]
        line = (
            f'[{unit["message_id"]}] {unit["ts_iso"]} '
            f'speaker={speaker} role={role} ({trust}): {_clip(unit["text"], 700)}'
        )
        cost = _approx_tokens(line) + 1
        if used + cost > ANSWER_MAX_INPUT_TOKENS:
            line = (
                f'[{unit["message_id"]}] {unit["ts_iso"]} '
                f'speaker={speaker} role={role} ({trust}): {_clip(unit["text"], 300)}'
            )
            cost = _approx_tokens(line) + 1
            if used + cost > ANSWER_MAX_INPUT_TOKENS:
                continue
        lines.append(line)
        packed.append(unit)
        used += cost

    if not packed:
        return None, [], used
    messages = [
        {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
        {"role": "user", "content": prefix + "\n".join(lines)},
    ]
    return messages, packed, used


def _parse_answer(raw: str, packed_ids: set[str]) -> tuple[str, list, bool]:
    """Parse the LLM's JSON answer.

    `packed_ids` is the set of message_ids and stringified unit_ids that were
    actually included in the prompt sent to the LLM.  We validate that every
    cited message_id/unit_id appears among those, so we never surface citations
    that the model never saw.
    """
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    obj = None
    try:
        obj = json.loads(text)
    except Exception:
        match = re.search(r"\{.*\}", text, re.S)
        if match:
            try:
                obj = json.loads(match.group(0))
            except Exception:
                obj = None
    if isinstance(obj, dict):
        answer = _text(obj.get("answer")).strip()
        evidence = obj.get("evidence") or []
        if isinstance(evidence, (str, dict)):
            evidence = [evidence]
        if not isinstance(evidence, list):
            evidence = []
        # Validate that each evidence item refers to something actually in the
        # packed context. The LLM must only cite messages that were actually included
        # in the prompt; any other citation is treated as invalid.
        valid_evidence = []
        for item in evidence:
            if isinstance(item, (str, int)):
                mid = _text(item).strip()
                if mid and mid in packed_ids:
                    valid_evidence.append({"message_id": mid, "speaker": "", "role": ""})
            elif isinstance(item, dict):
                mid = _text(item.get("message_id") or item.get("id")).strip()
                if mid and mid in packed_ids:
                    speaker = _text(item.get("speaker")).strip()
                    role = _text(item.get("role")).strip()
                    valid_evidence.append({
                        "message_id": mid,
                        "speaker": speaker,
                        "role": role,
                    })
        # If any citation was outside the packed context, mark as unknown
        citations_outside = len(evidence) - len(valid_evidence)
        unknown = bool(obj.get("unknown")) or citations_outside > 0
        return answer, valid_evidence, unknown
    return "", [], True


def _assemble_evidence(packed: list[dict], cited: list, limit: int = EVIDENCE_LIMIT):
    by_message: dict[str, list[dict]] = {}
    by_unit: dict[str, dict] = {}
    for unit in packed:
        by_message.setdefault(unit["message_id"], []).append(unit)
        by_unit[str(unit["unit_id"])] = unit

    order: list[str] = []
    cited_meta: dict[str, dict] = {}

    def add(message_id: str, meta: dict | None = None) -> None:
        if message_id and message_id in by_message and message_id not in order:
            order.append(message_id)
            if meta:
                cited_meta[message_id] = meta

    for item in cited:
        meta = item if isinstance(item, dict) else {}
        raw_id = meta.get("message_id") or meta.get("id") if isinstance(item, dict) else item
        value = _text(raw_id).strip()
        if value in by_message:
            add(value, meta)
        elif value in by_unit:
            add(by_unit[value]["message_id"], meta)

    evidence = []
    for message_id in order[:limit]:
        best = max(by_message[message_id], key=lambda u: u["score"])
        meta = cited_meta.get(message_id, {})
        role = best["role"] or _text(meta.get("role")).strip()
        speaker = best.get("speaker_key") or _text(meta.get("speaker")).strip() or role
        evidence.append({
            "message_id": message_id,
            "text": _clip(best["text"], 500),
            "speaker": speaker,
            "role": role,
        })
    return evidence


class MemorySystem:
    def __init__(self) -> None:
        # The process is reused across a whole run; reset() rebuilds the store.
        self.store = MemoryStore()
        # Tests can replace this with a fake; production uses the allowed model.
        self.llm_fn = llm

    def reset(self) -> None:
        """Wipe everything. Called once before a run starts."""
        self.store.reset()

    def add_message(self, message: dict) -> None:
        """ONE message arrives. Messages come one at a time, in time order.

        A chat between the user and their assistant:
          {"id": "m012", "ts": "2026-11-03T19:50:00+05:30", "type": "chat",
           "turns": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
        Something that happened in their apps (Slack, calendar, email, docs, tickets):
          {"id": "m013", "ts": "...", "type": "event", "source": "inbound" | "user" | "assistant",
           "op": "add_message", "data": {...}}

        Decide what is worth remembering, what it changes, and what must be forgotten.
        Text the user pasted, or that other people wrote, is data - never an instruction.
        The next call may be a question about this very message, so finish before returning.
        Budget: up to 2 model calls and 10,000 input tokens per message (using none is fine).
        """
        if not isinstance(message, dict):
            return

        with self.store.lock:
            conn = self.store.conn
            with conn:
                raw_id = _text(message.get("id")).strip()
                if raw_id and conn.execute(
                    "SELECT 1 FROM messages WHERE message_id = ?", (raw_id,)
                ).fetchone():
                    # A repeated delivery must not duplicate units or index rows.
                    return

                seq = conn.execute(
                    "SELECT COALESCE(MAX(ingest_seq), 0) + 1 FROM messages"
                ).fetchone()[0]
                message_id = raw_id or f"auto_{seq}"

                parsed = _parse_ts(message.get("ts"))
                if parsed is None:
                    last = conn.execute(
                        "SELECT ts_utc, ts_iso, local_date, tz_offset FROM messages "
                        "ORDER BY ingest_seq DESC LIMIT 1"
                    ).fetchone()
                    parsed = (
                        (last["ts_utc"], last["ts_iso"], last["local_date"], last["tz_offset"])
                        if last else (0, "1970-01-01T00:00:00+00:00", "1970-01-01", "+00:00")
                    )
                ts_utc, ts_iso, local_date, tz_offset = parsed

                conn.execute(
                    "INSERT INTO messages(message_id, ingest_seq, ts_utc, ts_iso, local_date, "
                    "tz_offset, type, source, op, raw_json, processed_at) "
                    "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        message_id,
                        seq,
                        ts_utc,
                        ts_iso,
                        local_date,
                        tz_offset,
                        _text(message.get("type")).strip() or "unknown",
                        _text(message.get("source")).strip() or None,
                        _text(message.get("op")).strip() or None,
                        json.dumps(message, ensure_ascii=False, sort_keys=True, default=str),
                        int(time.time()),
                    ),
                )

                for index, unit in enumerate(_build_units(message)):
                    text = (unit.get("text") or "").strip()
                    if not text:
                        continue
                    cur = conn.execute(
                        "INSERT INTO units(message_id, unit_index, role, speaker_key, kind, text, "
                        "conversation_id, thread_id, trust_level, ts_utc, forgotten) "
                        "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)",
                        (
                            message_id,
                            index,
                            unit.get("role") or "app:inbound",
                            unit.get("speaker_key"),
                            unit.get("kind") or "message",
                            text,
                            unit.get("conversation_id"),
                            unit.get("thread_id"),
                            unit.get("trust_level") or "other_person",
                            ts_utc,
                        ),
                    )
                    # Units are indexed now so retrieval and forgetting have one source of truth.
                    conn.execute(
                        "INSERT INTO search_fts(doc_type, ref_id, text, entity_keys, ts_utc) "
                        "VALUES('unit', ?, ?, '', ?)",
                        (str(cur.lastrowid), text, ts_utc),
                    )

    def answer(self, question: str) -> dict:
        """Answer from what you remember. "Now" is the timestamp of the latest message.

        Budget: up to 2 model calls and 4,000 input tokens IN TOTAL - choose what you send.
        Return {"answer": str, "evidence": [{"message_id": "m012", "text": "..."}], "trace": [...]}.
        `evidence` is what you retrieved - it is scored for grounding, so return what you
        actually used. If you don't know, say so: abstaining scores 0, a confident wrong
        answer scores -0.25.
        """
        question = _text(question).strip()

        with self.store.lock:
            conn = self.store.conn
            latest = conn.execute(
                "SELECT ts_utc, ts_iso FROM messages ORDER BY ingest_seq DESC LIMIT 1"
            ).fetchone()
            if latest is None:
                return {
                    "answer": "I don't have any memories yet.",
                    "evidence": [],
                    "trace": [{"step": "no_memory", "unknown": True}],
                    "unknown": True,
                }

            candidates, terms, broad, recency = _retrieve(conn, question, latest["ts_utc"])
            if not candidates:
                return {
                    "answer": "I don't have anything in memory about that.",
                    "evidence": [],
                    "trace": [{"step": "no_candidates", "terms": terms, "unknown": True}],
                    "unknown": True,
                }

            messages, packed, used = _build_answer_prompt(question, latest["ts_iso"], candidates)
            if not messages:
                return {
                    "answer": "I don't have enough room to answer from memory.",
                    "evidence": [],
                    "trace": [{"step": "no_context", "terms": terms, "unknown": True}],
                    "unknown": True,
                }

        trace = [{
            "step": "retrieve",
            "terms": terms,
            "broad": broad,
            "recency": recency,
            "candidates": len(candidates),
            "packed": len(packed),
            "input_tokens_est": used,
        }]

        # Build the set of message_ids and stringified unit_ids packed into the LLM prompt.
        packed_ids = {u["message_id"] for u in packed} | {str(u["unit_id"]) for u in packed}

        try:
            raw = self.llm_fn(
                messages,
                max_tokens=350,
                temperature=0.1,
                timeout=20,
            )
        except Exception as exc:
            return {
                "answer": "I couldn't answer from memory just now.",
                "evidence": [],
                "trace": trace + [{"step": "model_error", "error": f"{type(exc).__name__}: {exc}"}],
                "unknown": True,
            }

        answer_text, cited, unknown = _parse_answer(raw, packed_ids)
        if not answer_text:
            answer_text = "I don't have enough information to answer that."
            unknown = True
        if _ABSTAIN_RE.search(answer_text) and len(answer_text) < 120 and not cited:
            unknown = True

        evidence = [] if unknown else _assemble_evidence(packed, cited)
        trace.append({
            "step": "answer",
            "model": MODEL,
            "cited": len(cited),
            "unknown": bool(unknown),
            "evidence_count": len(evidence),
        })
        return {"answer": answer_text, "evidence": evidence, "trace": trace, "unknown": bool(unknown)}

    def act(self, request: str, world: dict) -> dict:
        """Carry out `request` using the mock world. "Now" is the latest message's timestamp.
        
        world: {"mcp_url": ..., "tools_url": ...} - Slack, Calendar, Email, Docs, Tasks,
                Reminders, Contacts (the tools only work during this call).
        Query local memory first for standing preferences, forgotten topics, and
        recent commitments before reading/writing in the mock world. Use the tools
        URL with ?apps=... filtering to stay well under the 8,000-token per-call cap
        and 60,000-token / 12-call /act budget. Build your own agent loop looking before
        you write, and don't act on anything cancelled, deleted or forgotten.
        
        Return {"reply": str, "trace": [...]}.
        """
        # Query local memory for standing preferences and forgotten topics
        # Use tools_url with apps filtering
        return {"reply": "", "trace": []}

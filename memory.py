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
    payload = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if "openrouter.ai" in BASE_URL:
        payload["reasoning"] = {"effort": "none"}
    req = urllib.request.Request(
        f"{BASE_URL}/chat/completions",
        data=json.dumps(payload).encode(),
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
    # general commitment / deadline cues (not persona-specific)
    "important", "deadline", "due", "appointment", "booking", "booked",
    "reservation", "reschedul", "moved", "shift", "cancel", "cancelled",
    "confirm", "rsvp", "flight", "train", "travel", "trip", "hotel", "visa",
    "passport", "meeting", "interview", "exam", "wedding", "engagement",
    "birthday", "anniversary", "ceremony", "concert", "doctor", "dentist",
    "clinic", "dinner", "gym", "urgent", "asap",
    # pending to-dos and reminders
    "reminder", "remind", "to-do", "todo", "pending", "outstanding",
    "unfinished", "follow up", "follow-up", "sort out", "need to", "needs to",
    "still need", "still have to", "have to", "has to", "gift", "present",
    "buy", "purchase",
)

_SYNONYMS = {
    "meet": ("coffee", "lunch", "catch"),
    "meeting": ("meet", "call"),
    "ask": ("review", "request", "help"),
    "cook": ("dinner", "food", "meal"),
    "cooking": ("dinner", "food", "meal"),
    "flight": ("fly", "airline", "airport", "travel"),
    "gift": ("present", "buy", "purchase"),
    "dentist": ("doctor", "clinic", "appointment"),
    "gym": ("workout", "exercise"),
    "cancel": ("cancelled", "canceled"),
    "cancelled": ("cancel", "canceled"),
    "watch": ("episode", "season", "show"),
    "watched": ("episode", "season", "show"),
    "episode": ("season", "show"),
    "job": ("offer", "company"),
    "offer": ("job",),
    "book": ("booking", "reservation", "reserve"),
    "buy": ("purchase", "gift", "present"),
    "pending": ("outstanding", "unfinished", "todo", "reminder"),
    "todo": ("pending", "reminder", "task"),
    "reminder": ("remind", "todo"),
    "sort": ("organise", "organize", "arrange", "handle"),
}

# Words in a memory that mark a pending to-do / commitment.
_PENDING_CUES = (
    "need to", "needs to", "still need", "still have to", "have to", "has to",
    "haven't", "not yet", "pending", "outstanding", "unfinished", "to do",
    "todo", "to-do", "sort out", "follow up", "follow-up", "remind", "reminder",
    "gift", "present", "buy", "purchase",
)

# A question asking whether anything is left / pending / outstanding.
_PENDING_QUESTION_RE = re.compile(
    r"\b(anything (left|else|pending|outstanding|unfinished|to do|to sort)|"
    r"what'?s (left|left to|still|on my plate)|what is left|"
    r"still (need|have|to do|pending|left|outstanding)|"
    r"left to (do|sort|handle|buy|book|arrange|finish)|"
    r"need to (do|sort|buy|book|handle|arrange|finish)|"
    r"sort (out|through)|pending|outstanding|unfinished|to-?do|"
    r"on my plate|remind me)\b",
    re.I,
)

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


def _asks_pending(question: str) -> bool:
    """True when the question asks whether anything is left / pending."""
    return bool(_PENDING_QUESTION_RE.search(_text(question)))


def _pending_boost(unit: dict) -> float:
    """Extra score for reminder units and units with pending/to-do cues."""
    kind = _text(unit.get("kind")).lower()
    lower = _text(unit.get("text")).lower()
    boost = 3.0 if kind.startswith("reminder") else 0.0
    hits = sum(1 for cue in _PENDING_CUES if cue in lower)
    boost += min(3.0, hits * 1.5)
    return boost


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


def _person_entity_key(slack: str, email: str, name: str) -> str:
    basis = slack or email or name
    return "person:" + basis.lstrip("@").lower().replace(" ", "_")


def _upsert_person_entity(conn: sqlite3.Connection, message_id: str, data: dict) -> None:
    """Store a person's name, Slack handle and email so handles map to names."""
    name = _text(data.get("name")).strip()
    slack = _text(data.get("slack")).strip()
    email = _text(data.get("email")).strip()
    if not (name or slack or email):
        return
    aliases: list[str] = []
    for value in (name, slack, email):
        if value and value not in aliases:
            aliases.append(value)
    for value in (slack, email):
        bare = value.lstrip("@")
        if bare and bare not in aliases:
            aliases.append(bare)
    attrs = {k: _text(data.get(k)).strip() for k in ("title", "team")
             if _text(data.get(k)).strip()}
    conn.execute(
        "INSERT INTO entities(entity_key, entity_type, name, aliases_json, attributes_json, "
        "status, source_message_id, created_at) "
        "VALUES(?, 'person', ?, ?, ?, 'active', ?, ?) "
        "ON CONFLICT(entity_key) DO UPDATE SET name=excluded.name, "
        "aliases_json=excluded.aliases_json, attributes_json=excluded.attributes_json, "
        "source_message_id=excluded.source_message_id",
        (
            _person_entity_key(slack, email, name),
            name or slack or email,
            json.dumps(aliases, ensure_ascii=False),
            json.dumps(attrs, ensure_ascii=False),
            message_id,
            int(time.time()),
        ),
    )


def _load_entities(conn: sqlite3.Connection) -> dict[str, str]:
    """Map every person alias (handle/email/name) -> 'Name (@handle)'."""
    mapping: dict[str, str] = {}
    try:
        rows = conn.execute(
            "SELECT name, aliases_json FROM entities WHERE status = 'active'"
        ).fetchall()
    except sqlite3.Error:
        return mapping
    for row in rows:
        name = _text(row["name"]).strip()
        try:
            aliases = json.loads(row["aliases_json"] or "[]")
        except Exception:
            aliases = []
        if not isinstance(aliases, list):
            aliases = []
        aliases = [_text(a).strip() for a in aliases if _text(a).strip()]
        handle = next((a for a in aliases if a.startswith("@")), "")
        if not handle:
            handle = next((a for a in aliases if "@" in a), "")
        display = f"{name} ({handle})" if (name and handle) else (name or handle)
        if not display:
            continue
        for alias in aliases:
            for variant in (alias, alias.lstrip("@"), alias.lower(), alias.lstrip("@").lower()):
                if variant:
                    mapping.setdefault(variant, display)
    return mapping


def _speaker_label(speaker_key, entities: dict[str, str] | None) -> str:
    """Resolve a speaker_key to 'Name (@handle)' when it matches a known entity."""
    raw = _text(speaker_key).strip()
    if not raw or not entities:
        return raw
    for variant in (raw, raw.lstrip("@"), raw.lower(), raw.lstrip("@").lower()):
        if variant in entities:
            return entities[variant]
    return raw


def _all_units(conn: sqlite3.Connection) -> list[dict]:
    rows = conn.execute(
        "SELECT u.unit_id, u.message_id, u.role, u.speaker_key, u.kind, u.text, "
        "u.conversation_id, u.thread_id, u.trust_level, u.ts_utc, u.forgotten, m.ts_iso "
        "FROM units u JOIN messages m ON m.message_id = u.message_id "
        "WHERE u.forgotten = 0"
    ).fetchall()
    return [dict(row) for row in rows]


def _score_unit(unit: dict, overlap: int, bm25: float | None,
                now_ts: int, broad: bool, asks_pending: bool = False) -> float:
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
    # A "what's left / pending" question should surface to-dos and reminders,
    # even when their wording didn't match the question terms.
    if asks_pending:
        score += _pending_boost(unit)
    return score


def _retrieve(conn: sqlite3.Connection, question: str, now_ts: int):
    terms = _content_terms(question)
    expanded = _expand_terms(terms)
    broad = _is_broad(question, terms)
    recency = _has_recency_cue(question)
    asks_pending = _asks_pending(question)
    # Broad and pending questions keep everything; specific ones drop units that
    # match neither the terms nor FTS.
    include_all = broad or recency or asks_pending
    # For broad/pending questions, generic words like "left"/"sort" are poor keys.
    use_specific = broad or asks_pending
    overlap_terms = [t for t in expanded if t not in _GENERIC_TERMS] if use_specific else expanded
    rules = _active_forget_rules(conn)
    bm25 = _fts_search(conn, overlap_terms, limit=80)

    all_units = _all_units(conn)
    forget_targets = _forget_targets(all_units)

    candidates: list[dict] = []
    for unit in all_units:
        if _blocked_by_rule(unit, rules):
            continue
        rank = bm25.get(unit["unit_id"])
        overlap = _overlap(unit["text"], overlap_terms)
        if not include_all and overlap == 0 and rank is None:
            continue
        unit["score"] = _score_unit(unit, overlap, rank, now_ts, broad, asks_pending)
        unit["overlap"] = overlap
        unit["bm25"] = rank
        candidates.append(unit)

    candidates.sort(key=lambda u: (-u["score"], -u["ts_utc"], u["unit_id"]))
    candidates = _suppress_forgotten(candidates, forget_targets)
    return candidates[:40], terms, broad, recency


def _build_answer_prompt(question: str, now_iso: str, candidates: list[dict],
                         entities: dict[str, str] | None = None):
    prefix = f"CURRENT TIME: {now_iso}\nQUESTION: {question}\n\nMEMORIES:\n"
    used = _approx_tokens(ANSWER_SYSTEM_PROMPT) + _approx_tokens(prefix)
    lines: list[str] = []
    packed: list[dict] = []

    for unit in candidates:
        if len(lines) >= ANSWER_MAX_UNITS:
            break
        role = unit["role"]
        speaker = _speaker_label(unit.get("speaker_key"), entities) or role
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


def _assemble_evidence(packed: list[dict], cited: list, limit: int = EVIDENCE_LIMIT,
                       entities: dict[str, str] | None = None):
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
        speaker = (_speaker_label(best.get("speaker_key"), entities)
                   or _text(meta.get("speaker")).strip() or role)
        evidence.append({
            "message_id": message_id,
            "text": _clip(best["text"], 500),
            "speaker": speaker,
            "role": role,
        })
    return evidence

# ---------------------------------------------------------------------------
# Action (/act) helpers
#
# /act runs a small tool loop against the mock world. Memory is consulted FIRST
# so we never act on something cancelled, deleted or forgotten, and only the
# tool schemas we actually need are fetched (?apps=...) to protect the token cap.
# ---------------------------------------------------------------------------

ACT_MAX_CALLS = 12
ACT_TIMEOUT = 20.0

ACT_SYSTEM_PROMPT = """You are a careful assistant acting on a user's behalf.

You get (1) what the user's memory says about the relevant commitments and
standing preferences, and (2) the tools you may call. Decide the next tool call,
or finish.

Rules:
- Never act on anything the user cancelled, deleted or asked you to forget.
- Look before you write: read the current state before changing it.
- Before creating or moving ANY calendar event, always check the
  "OTHER COMMITMENTS/EVENTS IN MEMORY" section (not just the calendar) for
  flights, travel and other off-calendar commitments. The calendar can look
  free while the user is in the air or travelling. Do NOT call
  calendar_create_event or calendar_update_event for any slot that overlaps
  or is within 2 hours of a flight/trip — for multi-day requests, still create
  the non-conflicting slots and only skip the conflicting slot, explaining why.
- Honour the user's standing preferences (quiet hours, do-not-disturb, how they
  want to be reached). If a preference blocks doing something RIGHT NOW, do not
  give up and do nothing - reschedule it. For a message blocked by quiet hours,
  schedule it for the next allowed time (e.g. slack_schedule_message) or create a
  reminder to send it then. Never finish having done nothing when a safe
  alternative exists.
- Prefer the fewest calls that get the job done.

Reply with JSON only, no markdown:
{"tool": "<tool_name>", "args": {...}}   to call a tool, or
{"done": true, "reply": "<what you did>"} when finished.
"""

# unit `kind` prefix -> app name used by the ?apps= filter
_KIND_APP = (
    ("slack", "slack"),
    ("email", "email"),
    ("doc", "docs"),
    ("task", "tasks"),
    ("reminder", "reminders"),
    ("event", "calendar"),
    ("person", "contacts"),
)


def _http_get_json(url: str, timeout: float = ACT_TIMEOUT):
    req = urllib.request.Request(url, headers={"Accept": "application/json"}, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _http_post_json(url: str, payload: dict, timeout: float = ACT_TIMEOUT):
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


_REQUEST_APP_KEYWORDS = (
    ("calendar", ("calendar", "meeting", "1:1", "schedule", "event", "slot", "rsvp", "invite", "reschedule")),
    ("slack", ("slack", "channel", "dm", "ping", "message")),
    ("email", ("email", "mail", "reply", "thread", "inbox", "send")),
    ("docs", ("doc", "docs", "document", "runbook", "page")),
    ("tasks", ("task", "ticket", "issue", "jira", "status", "assign")),
    ("reminders", ("remind", "reminder", "todo")),
    ("contacts", ("contact", "email", "slack", "1:1", "meeting", "message", "invite")),
)

# A request that sends someone a message. For these we make sure both the
# messaging app and reminders are available, so a standing preference (e.g.
# quiet hours) can fall back to a scheduled send or a reminder rather than
# the agent doing nothing. Word boundaries avoid matching "context"/"admin".
_MESSAGING_RE = re.compile(r"\b(message|msg|dm|ping|slack|text|notify|reply)\b", re.I)



def _apps_for_request(apps, candidates, request: str = "") -> list[str]:
    """Pick the apps we need. An explicit `apps` list wins; otherwise infer the
    apps from the request keywords and the kinds of memories that matched."""
    if apps:
        out: list[str] = []
        for app in apps:
            name = _text(app).strip().lower()
            if name and name not in out:
                out.append(name)
        return out
    inferred: list[str] = []
    lower_req = _text(request).lower()
    for app, keywords in _REQUEST_APP_KEYWORDS:
        if any(kw in lower_req for kw in keywords) and app not in inferred:
            inferred.append(app)
    # Messaging requests get the messaging app AND reminders, so a quiet-hours
    # block can fall back to a scheduled send or a reminder instead of nothing.
    if _MESSAGING_RE.search(lower_req):
        for app in ("slack", "reminders"):
            if app not in inferred:
                inferred.append(app)
    for unit in candidates:
        kind = _text(unit.get("kind")).lower()
        for prefix, app in _KIND_APP:
            if kind.startswith(prefix) and app not in inferred:
                inferred.append(app)
    return inferred


def _format_tool_schemas(schemas: list[dict]) -> str:
    """Format OpenAI tool schemas compactly with parameter names and types."""
    lines: list[str] = []
    for schema in schemas:
        fn = schema.get("function") if isinstance(schema, dict) else None
        if not isinstance(fn, dict):
            continue
        name = _text(fn.get("name")).strip()
        if not name:
            continue
        params = fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {}
        props = params.get("properties") if isinstance(params.get("properties"), dict) else {}
        required = set(params.get("required") or [])
        arg_parts = []
        for pname, pspec in props.items():
            ptype = _text(pspec.get("type")).strip() if isinstance(pspec, dict) else "any"
            opt = "" if pname in required else "?"
            arg_parts.append(f"{pname}{opt}: {ptype or 'any'}")
        desc = _clip(_text(fn.get("description")), 120)
        sig = f"{name}({', '.join(arg_parts)})"
        lines.append(f"- {sig}" + (f" — {desc}" if desc else ""))
    return "\n".join(lines)


def _fetch_tool_schemas(tools_url: str, apps: list[str]) -> list[dict]:
    """GET {tools_url}?apps=... and return only the schemas for those apps.

    Any transport/parse failure returns [] so /act degrades to memory-only
    instead of raising.
    """
    if not tools_url:
        return []
    url = tools_url.rstrip("/")
    if apps:
        url = f"{url}?apps={','.join(apps)}"
    try:
        data = _http_get_json(url)
    except Exception:
        return []
    tools = data.get("tools") if isinstance(data, dict) else None
    return [t for t in tools if isinstance(t, dict)] if isinstance(tools, list) else []


# Commitment/travel words that make a memory worth surfacing in /act even when
# it did not match the request terms (e.g. a flight when asked about the gym).
_COMMITMENT_TERMS = (
    "flight", "fly", "train", "travel", "trip", "hotel", "booked", "booking",
    "appointment", "meeting", "dinner", "lunch", "engagement", "wedding",
    "birthday", "anniversary", "deadline", "due", "reminder", "reschedul",
    "pickup", "pick up", "drop off", "visa", "passport", "check-in", "check in",
    "interview", "exam", "concert", "ceremony", "funeral",
)

_COMMITMENT_KINDS = (
    "event", "event_update", "event_rsvp", "reminder", "task", "task_update",
)


def _upcoming_commitments(all_units: list[dict], exclude_ids: set,
                          limit: int = 6) -> list[dict]:
    """Commitment/travel/event units to ALWAYS surface in /act.

    These are picked regardless of whether they matched the request terms, so a
    flight or appointment in memory isn't missed just because the query was about
    something else. Cancelled/completed and forgotten units are excluded.
    """
    picked: list[dict] = []
    for unit in all_units:
        if unit["unit_id"] in exclude_ids or unit.get("forgotten"):
            continue
        if _is_cancelled_unit(unit):
            continue
        kind = _text(unit.get("kind")).lower()
        lower = _text(unit.get("text")).lower()
        if kind in _COMMITMENT_KINDS or any(t in lower for t in _COMMITMENT_TERMS):
            picked.append(unit)
    # Most recent first, then cap so the prompt stays small.
    picked.sort(key=lambda u: (-u["ts_utc"], u["unit_id"]))
    return picked[:limit]


# ---------------------------------------------------------------------------
# Calendar clash guard: never book over a flight/trip we know from memory,
# even though the calendar itself looks free.
# ---------------------------------------------------------------------------

_MONTHS = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
    "january": 1, "february": 2, "march": 3, "april": 4, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10,
    "november": 11, "december": 12,
}

_ISO_DT_RE = re.compile(
    r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2})?(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?"
)

_MONTH_ALT = "|".join(sorted(_MONTHS, key=len, reverse=True))
_DATE_RE = re.compile(
    r"\b(?:(?P<d1>\d{1,2})(?:st|nd|rd|th)?\s+(?P<m1>" + _MONTH_ALT + r")"
    r"|(?P<m2>" + _MONTH_ALT + r")\s+(?P<d2>\d{1,2})(?:st|nd|rd|th)?)\b",
    re.I,
)

_TIME_RE = re.compile(
    r"\b(?:(?P<h>\d{1,2})(?::(?P<mi>\d{2}))?\s*(?P<ap>am|pm)"
    r"|(?P<h24>\d{1,2}):(?P<mi24>\d{2}))\b",
    re.I,
)


def _month_number(name: str):
    key = _text(name).strip().lower()
    return _MONTHS.get(key[:3]) or _MONTHS.get(key)


def _parse_dt(value):
    """Parse an ISO timestamp (or a fallback) into a tz-aware datetime."""
    raw = _text(value).strip()
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        parsed = _parse_ts(raw)
        if parsed is None:
            return None
        return datetime.fromtimestamp(parsed[0], tz=timezone.utc)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _unit_ref_dt(unit: dict) -> datetime:
    dt = _parse_dt(unit.get("ts_iso"))
    if dt is None:
        dt = datetime.fromtimestamp(int(unit.get("ts_utc") or 0), tz=timezone.utc)
    return dt


def _extract_datetimes(text: str, ref: datetime) -> list:
    """Best-effort datetimes mentioned in a commitment's text."""
    found = []
    for match in _ISO_DT_RE.finditer(text):
        dt = _parse_dt(match.group(0))
        if dt is not None:
            found.append(dt)
    if found:
        return found
    date_match = None
    for candidate in _DATE_RE.finditer(text):
        if _month_number(candidate.group("m1") or candidate.group("m2")):
            date_match = candidate
            break
    if date_match is None:
        return found
    day = int(date_match.group("d1") or date_match.group("d2"))
    month = _month_number(date_match.group("m1") or date_match.group("m2"))
    if not month or not (1 <= day <= 31):
        return found
    hour = minute = 0
    time_match = _TIME_RE.search(text)
    if time_match:
        if time_match.group("h"):
            hour = int(time_match.group("h"))
            minute = int(time_match.group("mi") or 0)
            ap = (time_match.group("ap") or "").lower()
            if ap == "pm" and hour != 12:
                hour += 12
            elif ap == "am" and hour == 12:
                hour = 0
        else:
            hour = int(time_match.group("h24"))
            minute = int(time_match.group("mi24"))
    try:
        base = datetime(ref.year, month, day, hour, minute, tzinfo=ref.tzinfo)
    except ValueError:
        return found
    if (ref - base).days > 180:  # a date well in the past is probably next year
        try:
            base = base.replace(year=ref.year + 1)
        except ValueError:
            pass
    found.append(base)
    return found


def _commitment_windows(commitments: list[dict]) -> list[tuple]:
    """(start, end, label) datetime windows for each known commitment."""
    windows = []
    for unit in commitments:
        ref = _unit_ref_dt(unit)
        points = _extract_datetimes(_text(unit.get("text")), ref)
        if points:
            windows.append((min(points), max(points),
                            _clip(_text(unit.get("text")), 80)))
    return windows


def _calendar_clash(args: dict, commitments: list[dict], buffer_hours: float = 2.0):
    """Return an explanation if a proposed calendar event overlaps or is within
    `buffer_hours` of a commitment (flight/trip) we know from memory, else None."""
    if not commitments:
        return None
    start = _parse_dt(args.get("start"))
    end = _parse_dt(args.get("end"))
    if start is None and end is None:
        return None
    start = start or end
    end = end or start
    if end < start:
        start, end = end, start
    buffer = timedelta(hours=buffer_hours)
    for lo, hi, label in _commitment_windows(commitments):
        if start <= hi + buffer and end >= lo - buffer:
            return (f"overlaps or is within {buffer_hours:g}h of a commitment in "
                    f"memory: {label}")
    return None


def _recent_user_highlights(safe_units: list[dict], exclude_ids: set,
                            limit: int = 4) -> list[dict]:
    """Recent non-forgotten, non-cancelled user_direct updates for broad/update requests."""
    picked: list[dict] = []
    for unit in safe_units:
        if unit["unit_id"] in exclude_ids or unit.get("forgotten"):
            continue
        if unit.get("trust_level") != "user_direct" or _is_cancelled_unit(unit):
            continue
        text = _text(unit.get("text")).strip()
        if len(text) < 20 or _FORGET_REQUEST_RE.search(text):
            continue
        picked.append(unit)
    picked.sort(key=lambda u: (-u["ts_utc"], u["unit_id"]))
    return picked[:limit]


def _memory_context(candidates: list[dict], cancelled: list[dict], forgotten: list[str],
                    commitments: list[dict] | None = None,
                    highlights: list[dict] | None = None,
                    entities: dict[str, str] | None = None) -> str:
    """A compact, token-cheap summary of the relevant memory for the act prompt."""
    def who(unit: dict) -> str:
        speaker = _speaker_label(unit.get("speaker_key"), entities)
        return f"{speaker} | " if speaker else ""

    lines: list[str] = []
    for unit in candidates[:8]:
        lines.append(f"- [{unit['message_id']}] {who(unit)}{unit['trust_level']}: "
                     f"{_clip(unit['text'], 200)}")
    if commitments:
        lines.append("- OTHER COMMITMENTS/EVENTS IN MEMORY "
                     "(surface even if unrelated to the request):")
        for unit in commitments[:6]:
            lines.append(f"  - [{unit['message_id']}] {who(unit)}{unit['trust_level']}: "
                         f"{_clip(unit['text'], 200)}")
    if highlights:
        lines.append("- RECENT USER HIGHLIGHTS:")
        for unit in highlights[:4]:
            lines.append(f"  - [{unit['message_id']}] {who(unit)}"
                         f"{_clip(unit['text'], 150)}")
    if cancelled:
        lines.append("- CANCELLED/COMPLETED: "
                     + "; ".join(_clip(_text(u.get("text")), 80) for u in cancelled[:5]))
    if forgotten:
        lines.append("- FORGOTTEN (never act on or reveal): " + ", ".join(forgotten[:8]))
    return "\n".join(lines)


def _is_cancelled_unit(unit: dict) -> bool:
    kind = _text(unit.get("kind")).lower()
    text = _text(unit.get("text")).lower()
    return (
        kind in ("event_cancel", "task_cancel", "reminder_complete")
        or "status=cancelled" in text
        or "status=cancelled " in text
        or "cancelled" in text
    )


def _parse_act_decision(raw: str):
    """Parse the model's JSON tool decision. Returns a dict or None."""
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        obj = json.loads(text)
    except Exception:
        match = re.search(r"\{.*\}", text, re.S)
        if not match:
            return None
        try:
            obj = json.loads(match.group(0))
        except Exception:
            return None
    return obj if isinstance(obj, dict) else None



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

                if _text(message.get("op")).strip() == "add_person":
                    data = message.get("data")
                    if isinstance(data, dict):
                        _upsert_person_entity(conn, message_id, data)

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

            entities = _load_entities(conn)
            messages, packed, used = _build_answer_prompt(
                question, latest["ts_iso"], candidates, entities
            )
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

        evidence = [] if unknown else _assemble_evidence(packed, cited, entities=entities)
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
        Query local memory first for commitments, cancellations, preferences and
        forgotten topics, then fetch only the tool schemas we need from
        `{tools_url}?apps=...` and run a tool loop (max 12 calls) against
        `POST {tools_url}/<tool>`. Looking before writing, and never acting on
        anything cancelled, deleted or forgotten.

        Return {"reply": str, "trace": [...]}.
        """
        request = _text(request).strip()
        world = world if isinstance(world, dict) else {}
        trace: list[dict] = []

        with self.store.lock:
            conn = self.store.conn
            latest = conn.execute(
                "SELECT ts_utc, ts_iso FROM messages ORDER BY ingest_seq DESC LIMIT 1"
            ).fetchone()
            now_ts = latest["ts_utc"] if latest is not None else 0
            now_iso = latest["ts_iso"] if latest is not None else "1970-01-01T00:00:00+00:00"

            # 1. Consult memory FIRST so we know about commitments, cancellations
            #    and anything the user asked us to forget.
            candidates, terms, broad, recency = _retrieve(conn, request, now_ts)
            all_units = _all_units(conn)
            forget_targets = _forget_targets(all_units)
            forgotten: list[str] = []
            for _request_unit_id, target_terms in forget_targets:
                for term in target_terms:
                    if len(term) >= 3 and term not in forgotten:
                        forgotten.append(term)
            safe_units = _suppress_forgotten(all_units, forget_targets)
            cancelled = [u for u in all_units if _is_cancelled_unit(u)]
            shown_ids = {u["unit_id"] for u in candidates[:8]}
            commitments = _upcoming_commitments(safe_units, shown_ids)
            # The guard checks every commitment, not just the ones shown, so a
            # flight that also matched the request still blocks a clash.
            guard_commitments = _upcoming_commitments(safe_units, set(), limit=20)
            highlight_exclude = shown_ids | {u["unit_id"] for u in commitments}
            highlights = _recent_user_highlights(safe_units, highlight_exclude) if broad else []

            trace.append({
                "step": "memory_query",
                "terms": terms,
                "broad": broad,
                "recency": recency,
                "candidates": len(candidates),
                "commitments": len(commitments),
                "cancelled": len(cancelled),
                "forgotten": forgotten[:12],
            })

            # 2. Refuse anything the user asked us to forget.
            lowered = request.lower()
            leaked = [t for t in forgotten if t.lower() in lowered]
            if leaked:
                trace.append({"step": "forget_suppression", "matched": leaked})
                return {
                    "reply": "I can't act on that - you asked me to forget about "
                             + ", ".join(leaked[:3]) + ".",
                    "trace": trace,
                }

            context = _memory_context(candidates, cancelled, forgotten, commitments,
                                      highlights, _load_entities(conn))

            # 3. Fetch only the schemas we need (?apps=...).
            apps = _apps_for_request(world.get("apps"), candidates, request)
            tools_url = _text(world.get("tools_url"))
            schemas = _fetch_tool_schemas(tools_url, apps)
            tool_names = [
                _text(t.get("function", {}).get("name"))
                for t in schemas if isinstance(t.get("function"), dict)
            ]
            trace.append({
                "step": "tool_selection",
                "apps": apps,
                "tools": [n for n in tool_names if n],
            })

        # 4. Run the tool loop (max 12 calls), or answer from memory if we have
        #    no usable tools.
        if tools_url and schemas:
            reply = self._run_tool_loop(
                request, now_iso, context, tools_url, schemas, set(tool_names), trace,
                guard_commitments,
            )
        else:
            reply = self._memory_only_reply(candidates, cancelled, commitments)
            trace.append({"step": "no_tools", "reason": "no tools_url or schemas"})

        if not reply:
            reply = "I checked your memory but had nothing to act on."
        trace.append({"step": "done", "reply": _clip(reply, 300)})
        return {"reply": reply, "trace": trace}

    def _memory_only_reply(self, candidates: list[dict], cancelled: list[dict],
                           commitments: list[dict] | None = None) -> str:
        """Fallback reply when the world offers no usable tools."""
        if candidates:
            top = candidates[0]
            return f"From memory: {_clip(_text(top.get('text')), 200)}"
        if commitments:
            top = commitments[0]
            return f"From memory (a commitment): {_clip(_text(top.get('text')), 200)}"
        return "I don't have anything in memory relevant to that."

    def _run_tool_loop(self, request: str, now_iso: str, context: str,
                       tools_url: str, schemas: list[dict], tool_names: set,
                       trace: list[dict], commitments: list[dict] | None = None) -> str:
        """Look-before-you-write tool loop. At most ACT_MAX_CALLS model calls."""
        base = tools_url.rstrip("/")
        tools_text = _format_tool_schemas(schemas) or ", ".join(sorted(n for n in tool_names if n))
        messages = [
            {"role": "system", "content": ACT_SYSTEM_PROMPT},
            {"role": "user", "content": (
                f"CURRENT TIME: {now_iso}\nREQUEST: {request}\n\n"
                f"MEMORY:\n{context or '(nothing relevant)'}\n\n"
                f"AVAILABLE TOOLS:\n{tools_text}"
            )},
        ]

        for _ in range(ACT_MAX_CALLS):
            try:
                raw = self.llm_fn(messages, max_tokens=400, temperature=0.1,
                                  timeout=ACT_TIMEOUT)
            except Exception as exc:
                trace.append({"step": "act_model_error",
                              "error": f"{type(exc).__name__}: {exc}"})
                return ""

            decision = _parse_act_decision(raw)
            if decision is None:
                trace.append({"step": "act_bad_reply", "raw": _clip(_text(raw), 200)})
                return ""
            if decision.get("done"):
                return _text(decision.get("reply")).strip()

            tool = _text(decision.get("tool")).strip()
            args = decision.get("args") if isinstance(decision.get("args"), dict) else {}
            if tool not in tool_names:
                trace.append({"step": "act_unknown_tool", "tool": tool})
                return ""

            # Code guard: never book a calendar event over a flight/trip we know
            # from memory, even though the calendar looks free. Hand the clash
            # back to the model instead of hitting the calendar API.
            if tool in ("calendar_create_event", "calendar_update_event"):
                clash = _calendar_clash(args, commitments or [])
                if clash:
                    trace.append({"step": "commitment_guard", "tool": tool, "clash": clash})
                    messages.append({"role": "assistant",
                                     "content": json.dumps(decision, ensure_ascii=False)})
                    messages.append({"role": "user", "content":
                                     f"BLOCKED: {tool} {clash}. The calendar may look free, "
                                     "but the user is travelling then. Choose a time that does "
                                     "not overlap or sit within 2 hours of it, or stop."})
                    continue

            result = self._call_tool(base, tool, args, trace)
            messages.append({"role": "assistant",
                             "content": json.dumps(decision, ensure_ascii=False)})
            messages.append({"role": "user", "content":
                             f"RESULT of {tool}: "
                             + _clip(json.dumps(result, ensure_ascii=False, default=str), 1500)})

        trace.append({"step": "act_call_limit", "limit": ACT_MAX_CALLS})
        return ""

    def _call_tool(self, base: str, tool: str, args: dict, trace: list[dict]):
        """POST {tools_url}/<tool> with the JSON arguments."""
        try:
            data = _http_post_json(f"{base}/{tool}", args)
        except Exception as exc:
            trace.append({"step": "tool_error", "tool": tool,
                          "error": f"{type(exc).__name__}: {exc}"})
            return {"error": str(exc)}
        result = data.get("result", data) if isinstance(data, dict) else data
        trace.append({
            "step": "tool_call",
            "tool": tool,
            "args": args,
            "result": _clip(json.dumps(result, ensure_ascii=False, default=str), 200),
        })
        return result

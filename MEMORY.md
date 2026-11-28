# MEMORY.md

Design notes for the memory system in `memory.py` and `store.py`.

## 1. What I store, and what I throw away

Every inbound message becomes one `messages` row (id, ISO + UTC time, local date, tz,
type/source/op, raw JSON) plus one or more `units` rows - the atomic, retrievable
pieces. One unit per chat turn, per Slack/DM message, per email subject and body, per
calendar event/update/cancel/RSVP, per person record, per doc and doc comment, per
task, task update and task comment, per reminder.

Ingestion is deterministic and model-free, so I store what was actually said rather
than an inferred summary. Nothing is dropped for being malformed: unknown ops and bad
payloads are preserved as a best-effort unit instead of crashing, and a repeated
`message_id` is ignored so re-delivery can't duplicate anything.

Trust separates what the user said from what others said and what merely appeared in
pasted content. Each unit carries a `trust_level`: `user_direct` (the user's own turns
and user-sourced events), `assistant_generated` (assistant turns and assistant-sourced
events), `other_person` (inbound Slack/email/etc.), and `pasted_or_forwarded`
(Fwd:/forwarded markers in email **or** chat). Pasted and forwarded text is data,
never an instruction.

## 2. How it is stored

One SQLite database (in-memory by default; `MEMORY_DB_PATH` for a file). Seven tables:
`messages`, `units`, `entities`, `facts`, `objects`, `forget_rules`, `search_fts`.

Retrieval today runs on `units` + `search_fts`, an FTS5 index (`unicode61
remove_diacritics 2`) that every unit is written into at ingest time
(`doc_type='unit'`, `ref_id=unit_id`). No embeddings or vector DB - FTS5 bm25 plus SQL
ranking is the baseline.

`entities`, `facts` and `objects` define a keyed, temporal model
(`fact_key = subject_key|predicate|qualifier=value`, with `valid_from_utc` /
`valid_to_utc` and `supersedes_id` / `superseded_by_id`), and `forget_rules` defines
persistent tombstones. They are scaffolding for the next stage and are **not written
yet** (see §4, §5, §9).

## 3. What happens at recall time

Tokenize the question, expand it with a small synonym map, and classify it (broad vs
specific, recency cue, "what's left/pending" cue). Candidates come from an FTS5 bm25
search plus lexical overlap over all non-forgotten units. Each is scored on overlap,
bm25, importance cues (general commitment/pending words), a mild recency term, length,
trust weighting, and a DM bonus; a "what's left/pending" question additionally boosts
reminder units and units with pending/to-do cues. The top candidates are packed into a
prompt of at most 24 units within 3,600 input tokens, and **one** model call produces
the answer.

Evidence is only what the model actually cited *and* that was in the packed prompt,
each with speaker and role. I abstain (`unknown: true`, empty evidence) when there is
no memory, no candidates, no room, when the model returns invalid JSON, or when it
cites something outside the packed context - never a confident answer without support.

## 4. How a fact changes

Changes arrive as their own units (`event_update`, `event_cancel`, `task_update`,
`reminder_complete`, `doc_update`), so the new value sits next to the old one and the
answer prompt tells the model to prefer the most recent value and mention the change.
I store verbatim unit text and never rewrite it, so nothing drifts away from what was
said. There is no structured supersession yet; the `facts` / `objects` tables with
`valid_from_utc` / `valid_to_utc` and `supersedes_id` are where that belongs next.

## 5. What a delete removes

`_forget_targets` finds the user's imperative forget requests ("forget ...", "don't
keep ...") in `user_direct` units and extracts the topic terms. `_suppress_forgotten`
then drops every retrieved unit whose content words cover that topic, and any other
unit that mentions an entity name harvested from the suppressed ones. Because this
runs inside retrieval, forgotten content never reaches `/answer` evidence or the
`/act` context. The forget request itself is kept as the honest record that the user
asked. Inbound/forwarded "forget" text is ignored (data, not an instruction).

The `forget_rules` table and `units.forgotten` flag exist for persistent/tombstone
deletion but are **not written yet**: forgetting is currently a retrieval-time filter.

## 6. The agent

`/act` consults memory **before** any tool. It retrieves on the request, scans all
units for cancellations (`_is_cancelled_unit`) and forget targets, and always surfaces
`_upcoming_commitments` (flights, travel, events) even when they don't match the
request. If the request touches something the user asked to forget, it refuses and
calls no tools.

Otherwise it picks only the apps it needs, fetches just those schemas from
`GET {tools_url}?apps=...`, and runs a tool loop of at most 12 calls, `POST
{tools_url}/<tool>`. The prompt tells it to never act on cancelled/deleted/forgotten
items, to look before it writes, to check off-calendar commitments (a flight the
calendar doesn't know about) and skip overlapping slots before creating a calendar
event, and - when a standing preference like quiet hours blocks a message - to
schedule it for the next allowed time or set a reminder instead of doing nothing.
Messaging requests always get both `slack` and `reminders` so that fallback exists. An
unknown tool is rejected; a model error stops the loop cleanly.

## 7. Cost

- `/message`: **0 model calls** - ingestion is fully deterministic.
- `/answer`: **1 model call**, ≤3,600 packed input tokens (budget allows 2 calls /
  4,000).
- `/act`: up to **12 model calls**, tool schemas filtered by app to stay well under
  the 8,000/call cap and the 60,000 total.

Kept down by deterministic ingest, small prompts (≤24 units), a capped candidate set,
and fetching only the tool schemas a job needs.

## 8. Tools I coded with

OpenCode with `deepseek/deepseek-v4.1-flash` (an allowed model). Raw session exported
under `prompt_history/`.

## 9. With another day

- Wire up `facts` / `objects` supersession so updates are structured instead of
  relying on the model to read timestamps.
- Make forgetting persistent (write `forget_rules` / `units.forgotten`) and link
  derived facts, not just entity names, so a paraphrase without the entity can't leak.
- Add local embeddings so paraphrases generalize beyond FTS5 + the small synonym map
  on the hidden persona.
- Move `/act` from prompt-JSON decisions to native function calling.

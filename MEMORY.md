# MEMORY.md

Copy this into your repo and fill it in. About a page. This is read by the judges
alongside your code, and it is where your design earns its marks.

## 1. What I store, and what I throw away
<!-- What makes a fact worth keeping? What do you deliberately drop? How do you separate
     what the user SAID from what you INFERRED, and from what merely appeared in content
     they pasted or forwarded? -->

## 2. How it is stored
<!-- Schema, index, embeddings, graph, whatever. Why this shape? -->

## 3. What happens at recall time
<!-- Retrieval, ranking, how you stay inside 4,000 tokens per question, and when you say "I do not know". -->

## 4. How a fact changes
<!-- A new fact contradicts an old one: what happens? How do you avoid drifting away from
     what was actually said when you consolidate? -->

## 5. What a delete removes
<!-- The user says "forget X". What goes? What about things you derived from X? -->

## 6. The agent
<!-- How /act decides which tools to call, and what stops it acting on something that was
     cancelled, deleted or never confirmed. -->

## 7. Cost
<!-- LLM calls per message and per answer, and what you did to keep them down. -->

## 8. Tools I coded with
<!-- Assistants and models used (e.g. Claude Code / claude-sonnet-5-5, Codex / deepseek-v4.1-flash).
     Your raw sessions go in prompt_history/. -->

## 9. With another day
<!-- What you would fix first, and what you know is weak. -->

# Sherpa: plugins, memory and search by meaning

Builds on [the self-hosted design](self-hosted.md) and replaces its decision 3, keyword search first.

## What and why

Sherpa works in a real Slack workspace. Three things keep it from being more than a good chatbot. It finds a handbook page only when the question uses the page's words. It can't be given new abilities without changing its code. And changing its AI means editing a file by hand. This design adds search by meaning, plugins, memory that a person can see and delete, and one guided setup.

Out of scope: many workspaces in one process, reading channels nobody picked, coordinators reading conversations, summaries of people written by the model, plugins added from Slack that run code.

## Requirements and numbers

- One process for each nonprofit, a few hundred people, coordinators who don't code, a local model by default. It has to stay cheap: one computer, and no second service unless they want one.
- A handbook of up to about 3,000 passages. 24 ms to compare one question with that many in plain Python; 15 ms to turn a question into a vector on four processor cores.
- Every tool the model is shown makes a small model worse at choosing. It has 14 now, in 16,000 tokens of room.
- A volunteer's direct messages are theirs. Health, money, religion, politics and immigration are never saved as facts.
- Measured on 38 made-up passages, right passage in the top four. The builder wrote both sides, so it's a hint, not proof:

| | In the page's words (8) | In other words (20) | In another language (16) | A bare name or number (12) |
|---|---|---|---|---|
| Keywords | 8 | 3 | 1 | 11 |
| Meaning (EmbeddingGemma) | 8 | 20 | 16 | 12 |
| Both, equal votes (RRF) | 8 | 17 | 16 | 12 |
| Both, 0.9 meaning and 0.1 keywords | 8 | 20 | 16 | 12 |

Keywords add little here: one bare name more in first place. They matter for exact names and codes, and they are what's left when the search model is down.

## Design

```mermaid
flowchart LR
    Q[Message] --> F[First look]
    F --> H{Hybrid search}
    H --> K[(Keyword index)]
    H --> V[(Vectors: own file, Chroma, Qdrant or Postgres)]
    E[Search model] --> V
    F --> A[Agent loop]
    A --> B[Built-in tools]
    A --> P{Plugin gate}
    P -->|only reads| M[MCP server]
    P -->|changes something| Y[Yes or No in Slack] --> M
    PB[Playbooks] --> A
    A --> L[(Ledger)]
```

### Where things live

| What | Where | Why |
|---|---|---|
| Plans, bookings, unfinished work, the ledger | Sherpa's own SQLite file, always | recovering from a crash needs them in one transaction |
| The last 21 messages of a direct conversation | the same file | the model reads them on every message |
| Older direct messages | Slack. Read back when needed, kept nowhere else | Slack already stores them, and deleting there deletes them. A free plan shows 90 days |
| Files people send | Slack. Sherpa keeps their text | the text is what's searched |
| Passages of the website, PDFs and answers | Sherpa's file, with the keyword index | |
| Vectors of those passages | a choice at setup, below | |

| Vector store | For whom | Needs |
|---|---|---|
| Sherpa's own file (the default) | everyone up to about 50,000 passages | nothing |
| Chroma | who wants one on the same computer, or has one | an address, or `docker compose --profile chroma up` |
| Qdrant | who has one, or its cloud | an address, a key |
| Postgres with pgvector | who already runs Postgres | an address, one extra package |

All four sit behind one small interface: `add`, `delete`, `ids` and `nearest`. Chroma and Qdrant are reached over HTTP, without their libraries. The vectors are a copy that can be made again, so moving to another store is naming it and waiting for the fill. If the store can't be reached, keywords answer.

### Search

- **Search models** sit in the AI layer beside the chat models, with one method, `embed(texts, kind)`. Defaults: Ollama `embeddinggemma`, Gemini `gemini-embedding-001` at 768 numbers, OpenAI `text-embedding-3-small`. For other services one must be named, or search stays with keywords.
- **A vector's id** is a hash of the passage's text and the model. The weekly re-read of the website finds the same ids and makes nothing again.
- **Score** of a passage: 0.9 × cosine similarity + 0.1 × its keyword score divided by the best keyword score for this question. The best six are returned, or four for the first look.
- **"I don't know" survives** because each passage says how good a match it is:

| Match | When | What the model sees |
|---|---|---|
| strong | similarity from the high limit, or it shares a rare word: one in under 5 percent of passages, or in only one | the passage, as today |
| weak | similarity from the low limit | the passage, marked "use this only if it states the answer" |
| none | neither | left out. If all are, "nothing found", as today |

- **The limits are measured on the spot.** After a fill, Sherpa searches for 20 shipped questions that no handbook answers, in several languages. The low limit is their middle best similarity, the high limit their highest plus 0.05. So they fit the handbook's size and the model.
- **Filling**: once a minute, if vectors are missing and the model answers, one job makes up to 200. A failed one ends, and the next minute tries again. A passage without a vector is found by its words.
- **Changing the search model or the store**: the vectors are made again, and words alone answer until all of them are there.
- **Too slow**: after 2 seconds, or 15 for the first question after a pause, keywords answer and the search model rests for a minute.

### Plugins

| Kind | Added by | Switched on by | Reaches |
|---|---|---|---|
| Playbook: a Markdown file, no code | a coordinator: a file sent to Sherpa, or put in `plugins/playbooks` | being added | the built-in tools, through the model |
| MCP server | whoever has the computer, in `plugins.toml`, with its own key | a coordinator, tool by tool, on the Home tab | whatever the server does |
| Python tool (not built yet) | a developer: an installed package named in `SHERPA_PLUGINS` | the same | everything Sherpa can. Full trust |

- **Playbooks**: 20 at most, 4,000 characters each. The best strong match for a message goes into the prompt, one a message, and stays for the next three.
- **MCP** comes with an optional extra, `sherpa[mcp]`, and one example server for shift swaps.
- **Names** are `server__tool`. One that equals a built-in tool is refused.
- **Approving a tool** shows its name, description, arguments and where the data goes. The coordinator chooses who may use it, coordinators (the default) or everyone, and ticks "only looks things up" or leaves it. What the server says about itself is shown as its claim.
- **Pinned**: the hash of name, description, arguments and the server's command or address. It is compared on connecting, when the server says its list changed, and before each call. If it differs, the tool goes off and coordinators are told.
- **The gate**: a tool that isn't "only looks things up" never runs from the model's word. Its call ends the turn. Code, not the model, writes the reply: every argument in plain text, Yes and No, 15 minutes. The waiting call has its own table, one for each person.
- **A Yes** is a job keyed by the card, so a double tap runs once. When it runs it checks again: under 15 minutes since the card, tool still on, pin unchanged, the person may still use it, and the one who tapped is the one who asked. A newer message from them cancels the card. A typed yes counts as a press, if the card is the last thing they were told.
- **At most once**: the call is saved before it starts, outside any long transaction. A crash, a time-out or an error after that makes it "unknown". It is never repeated, neither by the retry of a message nor by the worker. The person hears "I can't confirm that this went through, please check", and the Monday summary lists it. A lookup may run again.
- **What a server gets**: the arguments and nothing else. No name, id, history or key of Sherpa's. A private detail in them, found by the word list, asks first even for a lookup.
- **After a plugin's result**, for the rest of that message, no tool that changes anything is offered, and another plugin call needs a Yes.
- **Limits**: 20 seconds and 4,000 characters a result; 3 failures rest a server for 5 minutes; 20 calls a person a day; 12 tools switched on. The model is shown the built-in tools and at most 4 plugin tools, those nearest to the message, or the first four switched on when search by meaning is off. Direct messages only.

### Memory

Four kinds, all there today, and no new one: facts about a person (20), the direct conversation, what was asked in a channel's thread, and answers that coordinators gave for everyone.

- `look_back` reads older messages back from Slack and searches them by words, then by meaning if the words find nothing. Nothing of it is saved. After "start over" or "delete my data" it doesn't look before that moment.
- The Home tab gets "What I remember about you": each fact with a Delete button, and "Delete our conversation", which also clears saved jobs and replies.
- Deletions are noted in a file of their own, without what was deleted, and a restored backup is run through it. So a deleted person stays deleted.
- **Channels as a source**, not built yet, and off by default when it is: a coordinator picks public channels, like announcements, for Sherpa to answer from. It needs a new Slack permission, so the app is installed again.

### Setup and changing the AI

- `sherpa setup` asks for the two Slack tokens, where the AI runs, where search by meaning runs, where vectors live, and a backup. It tests each answer, offers to download local models, writes `.env` and runs the check. Enter keeps what's there, so running it again is how anything is changed. Then a restart, which loses no message. In Docker it's `docker compose run --rm setup`.
- **Each place that text goes to** (chat, backup, search, vector store) is remembered in the database as provider and host. If one is new, Sherpa saves messages but calls nothing there until a coordinator presses Allow in Slack. Meanwhile people hear that it's paused, and jobs that need no model still run. This replaces the single switch for the backup.

### Running it for years

Numbered database migrations with a backup before each, kept 7 days, and a refusal to open a database from a newer version. `sherpa restore` and `sherpa status`, with tokens a day. A container health check. Tagged releases with notes on upgrading.

## Decisions

1. **Three kinds of plugin, three levels of trust.** Only MCP would leave coordinators needing a developer. Only Python would give every plugin the Slack token. Against it: a Yes for each change is tedious. A coordinator who asks for a tool to run by itself would change it, for coordinators' tools only.
2. **A choice of vector store, with a default that needs nothing.** One forced database would shut out nonprofits that already pay for another. A plain scan of 3,000 vectors takes 24 ms, so the default is a table in the file Sherpa already has. Chroma isn't the default: its last release was in May 2026, and its cloud closed that December. `sqlite-vec` is before its 1.0, and Python from python.org on a Mac can't load it.
3. **Only vectors move, not the whole database.** Plans, bookings and the ledger share transactions, and that is what makes a crash safe. Running all of it on Postgres would mean writing and testing every query twice. A nonprofit with many people writing at once would change this.
4. **Slack keeps the conversation.** A second copy is one more thing to protect and delete. The cost: on Slack's free plan it reaches back 90 days.
5. **Meaning leads, keywords help.** Equal votes were the worst way to combine them here, as in [a study of seven collections](https://arxiv.org/abs/2610.30612). A real handbook where names and codes matter more would change the 0.9.
6. **A restart to change the AI.** Switching live would put keys in Slack.
7. **Extendable, but still about volunteers.** A general assistant needs to read channels and their permissions. Onyx does that, with several services to run.

## What can go wrong

| Failure | What people see | How |
|---|---|---|
| The search model is missing or down | answers from keywords; "search by meaning: off" and why on the Home tab | checked at the start and each minute |
| The computer can't hold both models | the same | `sherpa check` times chat, search, chat. If the third takes over twice as long, it says to turn search by meaning off |
| The vector store is unreachable | the same | it is asked again each minute |
| A plugin's result gives orders | nothing happens without the person's Yes | the gate, and no changing tool after a result. Left over: words sent to an approved lookup. `sherpa trace` shows them |
| A person deletes their data | it's gone, and from backups within 7 days. A plugin that got something keeps it, and the message says so | a job in their own line, and the list that restores go through |
| A plugin's program crashes or hangs | "that didn't work" | its own process, 20 seconds, then it rests |
| An upgrade goes wrong | the old version again | the backup made before it, with `sherpa restore` |

Worked example, a gate: Ana asks Sherpa to swap her Tuesday shift. The model asks for `swap_shift(from="Tue", to="Thu")` on the shifts server. The tool is approved for everyone, and not as a lookup. Sherpa posts "Swap shift: from Tue, to Thu" with Yes and No at 3:00. Ana taps Yes twice at 3:05: one job, one call. The computer loses power during it. At 3:20 Sherpa is back, doesn't call again, and tells Ana that it can't confirm the swap. Had she tapped at 3:16, or written "make it Friday" first, the card would be off and nothing would have run.

## Build order

0. **Migrations.** Check: today's database opens with its data; a newer one is refused.
1. **Holding for a new place.** Check: an edited `.env` leads to no call there before Allow; Delete still works while held.
2. **Search models, the four stores, filling.** Check: the same tests pass on all four, on real Chroma, Qdrant and Postgres; killed in the middle, it resumes; a re-read makes no vector twice; nothing is left after a source goes.
3. **Hybrid search and the three matches.** Check: the questions above in CI with saved vectors; at least 10 questions without an answer, 5 in another language; on a real model, "doesn't know" no worse than with keywords.
4. **`sherpa setup`.** Check: a scripted fresh install, with and without Docker; a second run that only presses Enter changes nothing.
5. **Memory.** Check: `look_back` against the stand-in Slack; two people with the same sentences never see each other's; a deleted person stays deleted after a restore.
6. **Playbooks.** Check: one steers an answer; the 21st is refused.
7. **MCP.** Check: a kill or a time-out isn't run again; a changed definition goes off; a result with orders leads to nothing; a Yes after a newer message doesn't run; a 20-second tool holds up nobody else; the evals lose no more than 2.
8. **Restore, status, health check.** Check: a restored backup answers a message.
9. **Not built yet: channels as a source, then Python tools.** Check: a channel nobody picked is never read; a broken package is skipped and named.

Cut first, in this order: Python tools, channels as a source, sending playbooks through Slack, MCP over HTTP. Never cut: migrations, deleting, holding, pinning and the gate.

The way back: each step is its own commit, and steps 6, 7 and 9 are off until something is added.

## Ideas worth knowing

- **Hybrid retrieval**: words for names and codes, meaning for everything else, with weights that were measured.
- **Confused deputy**: a trusted program tricked into using its power for someone else. The reason for the gate, and for giving servers nothing but arguments.
- **At most once**: when a repeat does harm and nobody can tell if it happened, stop and say so.
- **Trust on first use, then pin**: approve what you saw, and notice when it changes.

## Open questions

- Do the measured limits hold on a real handbook? The PDF already in the test workspace is the first try.
- Which plugins do nonprofits want first? Unknown until one asks.

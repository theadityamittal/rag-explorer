# Sherpa

**A Slack agent that walks new nonprofit volunteers through onboarding.**

[![CI](https://github.com/theadityamittal/sherpa/actions/workflows/ci.yml/badge.svg)](https://github.com/theadityamittal/sherpa/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

When someone joins your Slack workspace, Sherpa says hello, asks which role they're joining, and works through a short plan with them: what you do, what the role involves, the key policies, their team's channel, orientation. It answers from your own website and handbook, and passes what it can't answer to a person.

Each organization runs its own copy, on a computer that stays on, with an AI model on that same computer or a cloud service of its choice. There's no server to rent and nobody else holds your data.

> **Status:** new, and not yet used by real volunteers. It has run in one real Slack workspace, a test one. Beyond that it's tested against a stand-in for Slack, described [below](#how-its-tested).

See what a conversation looks like, with no keys and no Slack:

```bash
git clone https://github.com/theadityamittal/sherpa && cd sherpa
docker compose build
docker compose run --rm sherpa demo
```

## What it does

**For a volunteer**
- Builds a plan of 5 to 8 steps for their role, ticks steps off, and changes the plan when they change their mind.
- Answers questions and names the page each answer came from. If your handbook doesn't say, it says so and offers to ask a coordinator.
- Adds them to a channel, books orientation and sends a calendar file, drafts an introduction they can post, and sets reminders.
- Writes in their language, and remembers what the two of them talked about. They can see what it remembers about them and delete it.
- Finds the answer when the words are different, or the language is: "¿dónde aparco?" finds the page on parking.
- Answers questions in a channel too, when someone mentions it. It replies in a thread there, uses only the handbook, and knows what was asked in that thread before.

**For a coordinator**
- Setup is one form in Slack. Sherpa reads your website and any PDF you send it.
- Questions Sherpa can't answer arrive with an **Answer** button. You choose whether the answer is kept for everyone.
- Sherpa checks in, at most twice, with volunteers who go quiet, and sends you a summary every Monday.
- Ask "who hasn't booked orientation?" and it tells you.
- Send it a [playbook](docs/plugins.md), a short text on how you want a situation handled, and it follows that.
- Give it more tools with [plugins](docs/plugins.md). You switch on each one, and it asks before it changes anything.

## Set it up

You need a computer that stays on, [Docker](https://docs.docker.com/get-docker/), a Slack workspace where you may add apps, and an AI model: [on the same computer or in the cloud](#choosing-an-ai-model). It takes about half an hour.

**1. Get Sherpa.**

```bash
git clone https://github.com/theadityamittal/sherpa
cd sherpa
docker compose build
```

**2. Answer its questions.**

```bash
docker compose run --rm setup
```

It goes through everything and tries each answer on the spot:
- **Slack:** it gives you a link that creates the app with everything filled in, and tells you which two tokens to copy.
- **The AI:** on this computer with Ollama, or a service with a key. If Ollama doesn't have the model yet, it offers to download it. [Which to choose](#choosing-an-ai-model).
- **Search by meaning:** which model does it, and [where its vectors live](#search-by-meaning).
- **A backup AI,** if you want one.

Run it again whenever you want to change something. Enter keeps what's there. It all ends up in a file called `.env`, which you can edit by hand too.

**3. Start it.**

```bash
docker compose up -d
```

**4. In Slack, open Sherpa, go to its Home tab and press Set up.** An owner or admin of the workspace does this. Anyone who joins the workspace from then on gets a hello. People who are already there are left alone unless they write first.

<details>
<summary><b>Without Docker</b></summary>

You need Python 3.12 or newer. In the `sherpa` folder:

```bash
python3 -m venv .venv
.venv/bin/pip install .
.venv/bin/sherpa setup
.venv/bin/sherpa run
```

The database goes in a folder called `data`. Sherpa stops when you close the window, unless you set it up as a service.

</details>

<details>
<summary><b>Looking after it</b></summary>

- **Log:** `docker compose logs -f`
- **How it's doing, and what it has used:** `docker compose exec sherpa sherpa status`
- **What it did for the last messages, without their text:** `docker compose exec sherpa sherpa trace`
- **Backups:** made every day inside the data volume, seven kept. Copy them out with `docker compose cp sherpa:/data/backups .`
- **Go back to a backup:** `docker compose stop sherpa`, then `docker compose run --rm sherpa restore` lists them. People who had their data deleted since then stay deleted.
- **Update:** `git pull`, `docker compose build`, `docker compose up -d`. The database is brought up to date by itself, with a backup first.
- **If the computer was off:** Sherpa catches up on messages and new members when it's back, up to a week.

</details>

### Choosing an AI model

Sherpa needs a model that can use tools and that admits when it doesn't know. There are two ways to have one:

| | On your own computer, with [Ollama](https://ollama.com) (the default) | A cloud service, with a key |
|---|---|---|
| Needs | A computer with about 32 GB of memory or more. Inkling 2 Mini is the only model that has passed the test on one so far, see the [scores](docs/models.md) | Any computer |
| Costs | Nothing but electricity | A little for every message |
| Messages go to | Nobody | That company |

`sherpa check` tries your model on two easy questions and tells you if it's wrong or too slow, so you find out before your volunteers do. If your computer isn't up to it, use a cloud key. Gemini and OpenAI are built in, and so is any service with an OpenAI-style address.

For the full test, 51 short situations at a made-up food shelf:

```bash
docker compose run --rm sherpa eval
```

A model should pass nine in ten, and every one about safety and about admitting it doesn't know. The same command tests how well the model spots its own false claims.

<details>
<summary><b>A backup for when the AI fails</b></summary>

Choose one in the setup, and Sherpa asks a second model when the first is down or too slow. If it's another company's, it gets nothing until a coordinator allows it in Slack. The Monday summary counts how many messages went to the backup.

</details>

<details>
<summary><b>Other services, through LiteLLM</b></summary>

[LiteLLM](https://github.com/BerriAI/litellm) connects to many more. It's left out of the normal install, because it brings about sixty packages and copies with malware in them were published twice in 2026. Set `WITH_LITELLM=yes`, `AI_PROVIDER=litellm` and a model named LiteLLM's way in `.env`, then build again. This installs one version whose files are checked against known hashes. Without Docker: `pip install --require-hashes -r requirements/litellm.txt`.

</details>

### Changing to another AI

Run the setup again and restart. No message is lost, and the plans, bookings and handbook stay. If messages would now go to a company they didn't go to before, Sherpa keeps them and asks a coordinator in Slack first. The Home tab always says where they go.

### Search by meaning

Searching by words alone finds "parking" when somebody writes "parking". With a search model it also finds it for "where do I leave my car?", in any language. On 54 questions about a made-up handbook, with a free model of 620 MB that runs on most computers, the right passage was among the first four this often:

| | By words alone | By meaning and words |
|---|---|---|
| Asked in the handbook's words | 8 of 8 | 8 of 8 |
| Asked in other words | 3 of 20 | 19 of 20 |
| Asked in another language | 1 of 16 | 16 of 16 |

`sherpa eval --search` runs this on your own model in a few seconds. If the search model is down, words alone answer.

The numbers it searches by, called vectors, can live in one of four places. All four pass the same tests.

| | For whom |
|---|---|
| Sherpa's own file (the default) | almost everyone. Nothing to install |
| [Chroma](https://www.trychroma.com) | you want one on the same computer, free, or have one. With Docker, the setup starts it for you. Without Docker, start it before the setup and keep it running: `uvx --python 3.12 --from chromadb==1.5.9 chroma run --path ~/chroma-data` |
| [Qdrant](https://qdrant.tech) | you have one, or use its cloud |
| Postgres with [pgvector](https://github.com/pgvector/pgvector) | you already run Postgres. Without Docker: `.venv/bin/pip install '.[postgres]'` |

Only vectors go there, never the text. They can be made again at any time, so you can move to another one by choosing it in the setup.

### What happens to people's messages

Slack keeps the conversation. On your computer Sherpa keeps the last 21 messages with each person, and reads older ones back from Slack when they matter, which on Slack's free plan means the last 90 days. What was asked in channels is kept for 90 days, and a record of what it did, like the questions it passed on, for 30. Their name, role, plan, bookings and the few facts it noted stay until they ask to be deleted. With Ollama the AI runs there too, so apart from Slack nobody else sees them. With a cloud service they're sent to that company, so read its terms on how it uses them. Free plans often allow training on what you send. Coordinators see a volunteer's role, progress, bookings, when they last wrote and the questions passed on, but not the conversation. Anyone can write "delete my data" to Sherpa, or delete single things on its Home tab.

## How it works

```mermaid
flowchart LR
    S[Slack] <-->|Socket Mode| L[Listeners]
    L -->|save, then acknowledge| I[(Inbox)]
    I --> W[Workers<br/>one message per person at a time]
    W --> A[Agent loop]
    A <--> M[AI model<br/>local or cloud]
    A <--> T[13 tools]
    A <-->|a Yes first| P[Plugins<br/>MCP servers]
    T --> H[Search<br/>meaning and words]
    H --> V[(Vectors<br/>own file, Chroma,<br/>Qdrant or Postgres)]
    T --> D[(SQLite)]
    T --> S
    C[Scheduler] -->|reminders, check-ins, summary| I
```

A few decisions worth a look:

- **Nothing is lost and nothing happens twice.** Slack wants an answer within three seconds, so an event is saved before it's acknowledged and worked on afterwards. Every tool call that changes something is written down first. If the program dies halfway, the retry finishes from those notes instead of doing it again, and a message whose fate is unknown is looked up in Slack before it's resent.
- **The model proposes, code decides.** The model picks the tools and writes the words. Code keeps the rules: one step in progress, who may do what, how many places are left. A tool always acts for the person who's writing, so no wording can make it act for someone else.
- **Every question is looked up before the model speaks.** Small models like to answer from thin air. So code searches the handbook for each message first, and an answer that names no source is sent back once to look again. On one small model this took handbook questions from 0 to 7 of 8 right.
- **It can't claim what it didn't do.** Models sometimes write "I've cancelled your orientation" and never call the tool. So before a reply goes out, the model is asked which actions that reply says are done, in whatever language it's in, and code compares the answer with the record. A false claim goes back once to be put right. If it's still there, the volunteer reads that it didn't work. This costs one short extra request per message.
- **Private details wait for a yes.** If a question for a coordinator has the volunteer's name or a health, money or legal detail in it, the model must reword it. If the detail has to stay, the volunteer sees the question first and decides. The word list is English and won't catch everything, so they're also shown the exact words that were sent.
- **Sources are checked.** The model points to passages by number. Their links are filled in by code, and a web address that wasn't in what the model read is taken out.
- **Search by meaning still knows when to say "I don't know".** Meaning always finds something, so a score has to say how good it is. No fixed number fits every handbook and model. So after reading a handbook, Sherpa searches it for 20 questions that no handbook answers, and learns how near a wrong passage comes. What isn't nearer is left out, or marked for the model as only related.
- **Vectors are a copy.** One step makes them match the passages. So adding, deleting, a new model, another database and an emptied one are all the same code, and a search never shows a page that's gone.
- **A plugin runs at most once, after a Yes that code asks for.** The card is written by code, not by the model. The call is noted before it's made, and one that was cut short is reported, not repeated.
- **Any model, one small interface.** The agent knows one method, `reply(messages, tools)`. Each provider is a short class behind it. Ollama gets its own, because its OpenAI-style address can't say how long a prompt may be, and cuts off what doesn't fit without saying so.
- **One program and one file.** An earlier design ran on six AWS Lambda functions for many workspaces at once. Most of its bugs were in the joins between them. It's still in this repository's history.

The full reasoning, with what can go wrong and what happens then, is in two design notes: [the program itself](docs/design/self-hosted.md), and [search, memory and plugins](docs/design/plugins-memory-search.md).

To add something Sherpa can do, write one class in [`src/sherpa/agent/tools`](src/sherpa/agent/tools) and give it a case in the evals.

## How it's tested

```bash
pip install -e ".[dev]"
pytest
```

The tests run the real program, with the real Slack library, against [a stand-in Slack](tests/simulator/slack.py) that enforces scopes, required fields and the three second limit, along with a stand-in website and AI service.

- **Four databases:** the same tests on Sherpa's own file and on real Chroma, Qdrant and Postgres.
- **Plugins:** a real one in a process of its own that hangs, crashes, changes behind your back and gives orders.
- **Journeys and features:** a volunteer from hello to finished plan, and each feature on its own.
- **Things going wrong:** events sent twice or never, Wi-Fi dropping, Slack or the AI failing in every way they document, and the process killed over and over mid-message.
- **Random months:** made-up workspaces where people join, write, press buttons twice and go quiet while faults are injected. Run more with `SOAK_SEEDS=60 SOAK_DAYS=30 pytest tests/test_soak.py`.
- **A model in every part:** [`tests/simulator/stage.py`](tests/simulator/stage.py) lets AI agents play both the volunteers and the model behind Sherpa. Two rounds of that found the problems scripted tests can't, like a volunteer's name slipping into an answer saved for everyone.

- **Real models:** the [scores](docs/models.md) of each model that has taken the test, and the ones that haven't yet.

What none of this shows is whether Slack itself differs from the stand-in. That needs a real workspace.

## Background

The first version was a bot I built at [Changing the Present](https://changingthepresent.org), where onboarding went differently depending on who was running it. It cut intern onboarding from about five days to two, across 15 interns. Sherpa is that idea, rebuilt so any nonprofit can run it.

## Author

[Aditya Mittal](https://www.adityamittal.live/) · MIT license

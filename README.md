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
docker compose build && touch .env
docker compose run --rm sherpa demo
```

## What it does

**For a volunteer**
- Builds a plan of 5 to 8 steps for their role, ticks steps off, and changes the plan when they change their mind.
- Answers questions and names the page each answer came from. If your handbook doesn't say, it says so and offers to ask a coordinator.
- Adds them to a channel, books orientation and sends a calendar file, drafts an introduction they can post, and sets reminders.
- Writes in their language, and remembers what the two of them talked about.
- Answers questions in a channel too, when someone mentions it. It replies in a thread there, uses only the handbook, and knows what was asked in that thread before.

**For a coordinator**
- Setup is one form in Slack. Sherpa reads your website and any PDF you send it.
- Questions Sherpa can't answer arrive with an **Answer** button. You choose whether the answer is kept for everyone.
- Sherpa checks in, at most twice, with volunteers who go quiet, and sends you a summary every Monday.
- Ask "who hasn't booked orientation?" and it tells you.

## Set it up

You need a computer that stays on, [Docker](https://docs.docker.com/get-docker/), a Slack workspace where you may add apps, and an AI model: [on the same computer or in the cloud](#choosing-an-ai-model). It takes about half an hour.

**1. Get Sherpa.**

```bash
git clone https://github.com/theadityamittal/sherpa
cd sherpa
cp .env.example .env
docker compose build
```

**2. Create the Slack app.** This prints a link that opens Slack with everything filled in. Choose your workspace, then **Create**. If Slack refuses it, add `--plain` for a version without Slack's newer agent features.

```bash
docker compose run --rm sherpa link
```

**3. Copy two Slack tokens into `.env`.** On your new app's page:
- **Basic Information**, then **App-Level Tokens**, then **Generate Token and Scopes**. Name it anything, add `connections:write`, and copy the token to `SLACK_APP_TOKEN`. It starts with `xapp-`.
- **Install App**, then **Install to Workspace**. Copy the token to `SLACK_BOT_TOKEN`. It starts with `xoxb-`.

**4. Choose the AI model in `.env`.** For Ollama, name a model you've pulled. For a cloud service, name the service and paste your key. [Which to choose](#choosing-an-ai-model).

**5. Check, then start.**

```bash
docker compose run --rm sherpa check
docker compose up -d
```

**6. In Slack, open Sherpa, go to its Home tab and press Set up.** An owner or admin of the workspace does this. Anyone who joins the workspace from then on gets a hello. People who are already there are left alone unless they write first.

<details>
<summary><b>Without Docker</b></summary>

You need Python 3.12 or newer. In the `sherpa` folder:

```bash
python3 -m venv .venv
.venv/bin/pip install .
.venv/bin/sherpa link
.venv/bin/sherpa check
.venv/bin/sherpa run
```

The database goes in a folder called `data`. Sherpa stops when you close the window, unless you set it up as a service.

</details>

<details>
<summary><b>Looking after it</b></summary>

- **Log:** `docker compose logs -f`
- **What it did for the last messages, without their text:** `docker compose exec sherpa sherpa trace`
- **Backups:** made every day inside the data volume, seven kept. Copy them out with `docker compose cp sherpa:/data/backups .`
- **Update:** `git pull`, `docker compose build`, `docker compose up -d`
- **If the computer was off:** Sherpa catches up on messages and new members when it's back, up to a week.

</details>

### Choosing an AI model

Sherpa needs a model that can use tools and that admits when it doesn't know. There are two ways to have one:

| | On your own computer, with [Ollama](https://ollama.com) (the default) | A cloud service, with a key |
|---|---|---|
| Needs | A computer with about 32 GB of memory or more. Inkling 2 Mini is the only model that has passed the test on one so far, see the [scores](docs/models.md) | Any computer |
| Costs | Nothing but electricity | A little for every message |
| Messages go to | Nobody | That company |

`sherpa check` tries your model on two easy questions and tells you if it's wrong or too slow, so you find out before your volunteers do. If your computer isn't up to it, use a cloud key. Gemini and OpenAI are built in, and so is any service with an OpenAI-style address. [`.env.example`](.env.example) has the lines for each.

For the full test, 51 short situations at a made-up food shelf:

```bash
docker compose run --rm sherpa eval
```

A model should pass nine in ten, and every one about safety and about admitting it doesn't know. The same command tests how well the model spots its own false claims.

<details>
<summary><b>A backup for when the AI fails</b></summary>

Set `BACKUP_AI_PROVIDER` and its key, and Sherpa can ask a second model when the first is down or too slow. It does nothing until a coordinator ticks the box for it in Sherpa's setup form in Slack, because messages then go to the backup's company. Coordinators always see on the Home tab where messages go, and the Monday summary counts how many went to the backup.

</details>

<details>
<summary><b>Other services, through LiteLLM</b></summary>

[LiteLLM](https://github.com/BerriAI/litellm) connects to many more. It's left out of the normal install, because it brings about sixty packages and copies with malware in them were published twice in 2026. Set `WITH_LITELLM=yes`, `AI_PROVIDER=litellm` and a model named LiteLLM's way in `.env`, then build again. This installs one version whose files are checked against known hashes. Without Docker: `pip install --require-hashes -r requirements/litellm.txt`.

</details>

### What happens to people's messages

What people write to Sherpa, and what they ask it in channels, is kept on your computer for 90 days. Their name, role, plan, bookings and the few facts it noted stay until they ask to be deleted. With Ollama the AI runs there too, so apart from Slack nobody else sees them. With a cloud service they're sent to that company, so read its terms on how it uses them. Free plans often allow training on what you send. Coordinators see a volunteer's role, progress, bookings, when they last wrote and the questions passed on, but not the conversation. Anyone can write "delete my data" to Sherpa.

## How it works

```mermaid
flowchart LR
    S[Slack] <-->|Socket Mode| L[Listeners]
    L -->|save, then acknowledge| I[(Inbox)]
    I --> W[Workers<br/>one message per person at a time]
    W --> A[Agent loop]
    A <--> M[AI model<br/>local or cloud]
    A <--> T[13 tools]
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
- **Search is plain keyword search.** The model thinks of other words for the same thing, and an empty result really means nothing was found. No second service, and no score to tune.
- **Any model, one small interface.** The agent knows one method, `reply(messages, tools)`. Each provider is a short class behind it. Ollama gets its own, because its OpenAI-style address can't say how long a prompt may be, and cuts off what doesn't fit without saying so.
- **One program and one file.** An earlier design ran on six AWS Lambda functions for many workspaces at once. Most of its bugs were in the joins between them. It's still in this repository's history.

The full reasoning, with what can go wrong and what happens then, is in [the design note](docs/design/self-hosted.md).

To add something Sherpa can do, write one class in [`src/sherpa/agent/tools`](src/sherpa/agent/tools) and give it a case in the evals.

## How it's tested

```bash
pip install -e ".[dev]"
pytest
```

The tests run the real program, with the real Slack library, against [a stand-in Slack](tests/simulator/slack.py) that enforces scopes, required fields and the three second limit, along with a stand-in website and AI service.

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

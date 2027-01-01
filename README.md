# Sherpa

**A Slack agent that walks new nonprofit volunteers through onboarding.**

[![CI](https://github.com/theadityamittal/sherpa/actions/workflows/ci.yml/badge.svg)](https://github.com/theadityamittal/sherpa/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

When someone joins your Slack workspace, Sherpa says hello, asks which role they're joining, and works through a short plan with them: what you do, what the role involves, the key policies, their team's channel, orientation. It answers from your own website and handbook, and passes what it can't answer to a person.

Each organization runs its own copy, on a computer that stays on, with an AI model on that same computer or a cloud service of its choice. There's no server to rent and nobody else holds your data.

> **Status:** new, and not yet used by real volunteers. It has run in one real Slack workspace, a test one, on a Mac with Chroma, first with a local model and then with Gemini. Beyond that it's tested against a stand-in for Slack, described [below](#how-its-tested).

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

[![Create the Slack app](https://img.shields.io/badge/Create_the_Slack_app-4A154B?style=for-the-badge)](https://api.slack.com/apps?new_app=1&manifest_json=%7B%22display_information%22%3A%7B%22name%22%3A%22Sherpa%22%2C%22description%22%3A%22Walks%20new%20volunteers%20through%20onboarding%22%2C%22background_color%22%3A%22%231f4d3a%22%7D%2C%22features%22%3A%7B%22agent_view%22%3A%7B%22agent_description%22%3A%22Sherpa%20gives%20each%20new%20volunteer%20an%20onboarding%20plan%2C%20answers%20questions%20from%20your%20handbook%2C%20and%20books%20orientation.%22%2C%22suggested_prompts%22%3A%5B%7B%22title%22%3A%22What%27s%20next%20for%20me%3F%22%2C%22message%22%3A%22What%27s%20my%20next%20onboarding%20step%3F%22%7D%2C%7B%22title%22%3A%22Book%20orientation%22%2C%22message%22%3A%22When%20can%20I%20come%20to%20orientation%3F%22%7D%5D%7D%2C%22app_home%22%3A%7B%22home_tab_enabled%22%3Atrue%2C%22messages_tab_enabled%22%3Atrue%2C%22messages_tab_read_only_enabled%22%3Afalse%7D%2C%22bot_user%22%3A%7B%22display_name%22%3A%22Sherpa%22%2C%22always_online%22%3Atrue%7D%7D%2C%22oauth_config%22%3A%7B%22scopes%22%3A%7B%22bot%22%3A%5B%22app_mentions%3Aread%22%2C%22assistant%3Awrite%22%2C%22channels%3Ajoin%22%2C%22channels%3Aread%22%2C%22channels%3Awrite.invites%22%2C%22chat%3Awrite%22%2C%22files%3Aread%22%2C%22files%3Awrite%22%2C%22im%3Ahistory%22%2C%22im%3Aread%22%2C%22im%3Awrite%22%2C%22users%3Aread%22%5D%7D%7D%2C%22settings%22%3A%7B%22event_subscriptions%22%3A%7B%22bot_events%22%3A%5B%22agent_session_stopped%22%2C%22app_home_opened%22%2C%22app_mention%22%2C%22message.im%22%2C%22team_join%22%5D%7D%2C%22interactivity%22%3A%7B%22is_enabled%22%3Atrue%7D%2C%22org_deploy_enabled%22%3Afalse%2C%22socket_mode_enabled%22%3Atrue%2C%22token_rotation_enabled%22%3Afalse%7D%7D)

You need a computer that stays on, [Docker](https://docs.docker.com/get-docker/), a Slack workspace where you may add apps, and an AI model: [on the same computer or in the cloud](#choosing-an-ai-model). It takes about half an hour, plus downloads.

1. **Press the button above.** Slack opens with the whole app filled in. Create it, then copy its [two tokens](docs/setup.md#3-create-the-slack-app).
2. **Get Sherpa and answer its questions.** It tries each answer on the spot.

   ```bash
   git clone https://github.com/theadityamittal/sherpa && cd sherpa
   docker compose build
   docker compose run --rm setup
   ```

3. **Start it.**

   ```bash
   docker compose up -d
   ```

4. **In Slack, open Sherpa's Home tab and press Set up.** An owner or admin does this. Then send it your handbook as a PDF.

Everyone who joins the workspace from then on gets a hello. People who are already there are left alone unless they write first.

**[The full guide](docs/setup.md)** has every step in detail, how to try it before your volunteers do, how to run it without Docker, and what to do when something doesn't work.

| Read more | |
|---|---|
| [Setting up](docs/setup.md) | what you need, and each step from nothing to the first hello |
| [Sherpa and Slack](docs/slack.md) | what each permission is for, and why the button isn't "Add to Slack" |
| [Where Sherpa keeps things](docs/databases.md) | its own file, Chroma, Qdrant or Postgres |
| [Playbooks and plugins](docs/plugins.md) | teach it how you do things, or give it new tools |
| [Looking after it](docs/looking-after-it.md) | backups, updates, going back |
| [How it works](docs/how-it-works.md) | what happens to a message, and why it's built this way |
| [How models do](docs/models.md) | test scores of AI models |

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

**Changing the model later** is safe to try. The one you have goes on answering while the new one takes this test, with questions from your own handbook if you've picked some. It takes over only if it passes, or if a coordinator says so in Slack. [How that works](docs/how-it-works.md#changing-the-model).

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
| [Chroma](https://www.trychroma.com) | you want one on the same computer, free, or have one. [How to start it](docs/databases.md#chroma) |
| [Qdrant](https://qdrant.tech) | you have one, or use its cloud |
| Postgres with [pgvector](https://github.com/pgvector/pgvector) | you already run Postgres |

Only vectors go there, never the text. They can be made again at any time, so you can move to another place by choosing it in the setup. [How to set up each one](docs/databases.md).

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
    A <--> T[14 tools]
    A <-->|a Yes first| P[Plugins<br/>MCP servers]
    T --> H[Search<br/>meaning and words]
    H --> V[(Vectors<br/>own file, Chroma,<br/>Qdrant or Postgres)]
    T --> D[(SQLite)]
    T --> S
    C[Scheduler] -->|reminders, check-ins, summary| I
```

- **Nothing is lost and nothing happens twice.** An event is saved before Slack is told it arrived, and every tool call that changes something is written down first. After a crash, the retry finishes from those notes.
- **The model proposes, code decides.** Code keeps the rules: who may do what, one step at a time, how many places are left. A tool always acts for the person who's writing, so no wording makes it act for someone else.
- **It can't claim what it didn't do.** Before a reply goes out, what it says is done is compared with the record of what was. A false claim goes back to be put right, or is replaced by the truth.
- **It can still say "I don't know".** Search by meaning always finds something. So Sherpa measures how near a wrong page comes in your own handbook, and leaves out what isn't nearer than that.
- **Any model, any of four databases.** Each sits behind one small interface, and changing it loses no message.

[How it works](docs/how-it-works.md) has the rest, with what each of these cost.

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

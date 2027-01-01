# Setting up Sherpa

From nothing to a volunteer getting a hello. Half an hour, plus downloads.

1. [What you need](#1-what-you-need)
2. [Get Sherpa](#2-get-sherpa)
3. [Create the Slack app](#3-create-the-slack-app)
4. [Answer the setup's questions](#4-answer-the-setups-questions)
5. [Start it](#5-start-it)
6. [Tell it about your organization](#6-tell-it-about-your-organization)
7. [Try it before your volunteers do](#7-try-it-before-your-volunteers-do)

## 1. What you need

| | |
|---|---|
| **A computer that stays on** | When it sleeps, Sherpa does too, and catches up when it's back. A Mac, a PC or a small server. It needs no public address, only an internet connection |
| **[Docker](https://docs.docker.com/get-docker/)** | Or Python 3.12 and a window that stays open, see [Without Docker](#without-docker) |
| **A Slack workspace** | Any plan. You must be allowed to add apps: by default everyone is, but an owner can [ask for approval first](https://slack.com/help/articles/222386767-Manage-app-approval-for-your-workspace). Slack's free plan allows [10 apps](https://slack.com/help/articles/27204752526611-Feature-limitations-on-the-free-version-of-Slack) and shows 90 days of messages |
| **An owner or admin of that workspace** | For step 6 only |
| **An AI model** | One of these: |
| on the same computer, free | [Ollama](https://ollama.com) and about 32 GB of memory. The model is a download of about 20 GB |
| from a cloud service, paid by use | a key from Gemini, OpenAI or a service with an OpenAI-style address. Any computer will do. Messages then go to that company. With a free Gemini key, Google may use them to improve its products, so use a paid one for real volunteers ([Google's page](https://ai.google.dev/gemini-api/docs/pricing)) |
| **Your handbook** | A website, one or more PDFs, or both. The better it is, the better the answers |

## 2. Get Sherpa

```bash
git clone https://github.com/theadityamittal/sherpa
cd sherpa
docker compose build
```

To see what it does first, with no Slack and no AI: `docker compose run --rm sherpa demo`.

## 3. Create the Slack app

Every organization makes its own Slack app. It's yours, and only your copy of Sherpa can use it. This link opens Slack with all of it filled in:

**[Create the Slack app](https://api.slack.com/apps?new_app=1&manifest_json=%7B%22display_information%22%3A%7B%22name%22%3A%22Sherpa%22%2C%22description%22%3A%22Walks%20new%20volunteers%20through%20onboarding%22%2C%22background_color%22%3A%22%231f4d3a%22%7D%2C%22features%22%3A%7B%22agent_view%22%3A%7B%22agent_description%22%3A%22Sherpa%20gives%20each%20new%20volunteer%20an%20onboarding%20plan%2C%20answers%20questions%20from%20your%20handbook%2C%20and%20books%20orientation.%22%2C%22suggested_prompts%22%3A%5B%7B%22title%22%3A%22What%27s%20next%20for%20me%3F%22%2C%22message%22%3A%22What%27s%20my%20next%20onboarding%20step%3F%22%7D%2C%7B%22title%22%3A%22Book%20orientation%22%2C%22message%22%3A%22When%20can%20I%20come%20to%20orientation%3F%22%7D%5D%7D%2C%22app_home%22%3A%7B%22home_tab_enabled%22%3Atrue%2C%22messages_tab_enabled%22%3Atrue%2C%22messages_tab_read_only_enabled%22%3Afalse%7D%2C%22bot_user%22%3A%7B%22display_name%22%3A%22Sherpa%22%2C%22always_online%22%3Atrue%7D%7D%2C%22oauth_config%22%3A%7B%22scopes%22%3A%7B%22bot%22%3A%5B%22app_mentions%3Aread%22%2C%22assistant%3Awrite%22%2C%22channels%3Ajoin%22%2C%22channels%3Aread%22%2C%22channels%3Awrite.invites%22%2C%22chat%3Awrite%22%2C%22files%3Aread%22%2C%22files%3Awrite%22%2C%22im%3Ahistory%22%2C%22im%3Aread%22%2C%22im%3Awrite%22%2C%22users%3Aread%22%5D%7D%7D%2C%22settings%22%3A%7B%22event_subscriptions%22%3A%7B%22bot_events%22%3A%5B%22agent_session_stopped%22%2C%22app_home_opened%22%2C%22app_mention%22%2C%22message.im%22%2C%22team_join%22%5D%7D%2C%22interactivity%22%3A%7B%22is_enabled%22%3Atrue%7D%2C%22org_deploy_enabled%22%3Afalse%2C%22socket_mode_enabled%22%3Atrue%2C%22token_rotation_enabled%22%3Afalse%7D%7D)**

1. Pick your workspace, press **Next**, then **Create**.
2. On the app's page, open **Basic Information** and scroll to **App-Level Tokens**. Press **Generate Token and Scopes**, give it any name, add the scope `connections:write` and press **Generate**. Copy the token. It starts with `xapp-`.
3. Open **Install App** and press **Install to Workspace**, then **Allow**. Copy the **Bot User OAuth Token**. It starts with `xoxb-`.

Keep both like passwords. Anyone who has them can act as Sherpa in your workspace. They go into the setup in the next step and nowhere else.

If Slack turns the link down, `docker compose run --rm sherpa link --plain` prints one without the newer agent features.

[What each permission is for, and why there's no "Add to Slack" button](slack.md).

## 4. Answer the setup's questions

```bash
docker compose run --rm setup
```

It tries every answer on the spot and tells you what's wrong with it. Nothing is saved until the end.

| It asks for | What to answer |
|---|---|
| The two Slack tokens | The ones you copied. They don't show as you paste |
| Which AI should answer | Ollama on this computer, or a service and its key. [How to choose](../README.md#choosing-an-ai-model) |
| Which model does the search by meaning | Enter is right for most. For Ollama it offers to download a small one, about 620 MB |
| Where that search keeps its numbers | Enter, for Sherpa's own file. Or Chroma, Qdrant or Postgres, see [Where Sherpa keeps things](databases.md) |
| A backup AI | Enter for none. Or a second service, for when the first is down |

At the end it checks everything once more. Every line should start with ✓. The answers are in a file called `.env`. Run the setup again to change something: Enter keeps what's there.

On Linux, Ollama has to listen to Docker too: start it with `OLLAMA_HOST=0.0.0.0`, and keep that port closed to the internet.

## 5. Start it

```bash
docker compose up -d
```

It starts again by itself when the computer does, if Docker does.

## 6. Tell it about your organization

An owner or admin opens Sherpa in Slack (under Apps), goes to its **Home** tab and presses **Set up**.

| Field | What it's for |
|---|---|
| Organization's name | how Sherpa introduces itself |
| Website | it reads up to 60 public pages, and again every week |
| Who answers what I can't? | the coordinator. Questions, and the Monday summary, go to them |
| Channels volunteers can join | public channels. Give each one a description in Slack, since that's how Sherpa tells whom it suits |
| Orientation times | up to five, with a place or link and how many people fit. Leave them empty if you hold none |
| Check-ins and summary | whether it writes to people who go quiet, and sends a summary on Mondays |

Then send it your handbook: drop the PDF into a direct message to Sherpa. It says when it has read it. It can have up to 20 MB and 300 pages, and must hold real text: scans, which are pictures of pages, can't be read.

From now on, everyone who joins the workspace gets a hello. People who are already there are left alone unless they write first.

## 7. Try it before your volunteers do

Join your workspace with a second email address, as a new volunteer would. Then:

1. Wait for the hello, and say which role you're joining for. You should get a plan.
2. Ask something the handbook answers, in your own words. It should name the page.
3. Ask something it doesn't answer. It should say so and offer to ask the coordinator.
4. Say yes to that, and answer it from the coordinator's account.
5. Book an orientation, then cancel it.

For the full test of the AI, 51 short situations: `docker compose run --rm sherpa eval`.

## Without Docker

You need Python 3.12 or newer. In the `sherpa` folder:

```bash
python3 -m venv .venv
.venv/bin/pip install '.[mcp]'
.venv/bin/sherpa setup
.venv/bin/sherpa run
```

- `[mcp]` is for [plugins](plugins.md). For vectors in Postgres, use `'.[mcp,postgres]'`.
- Wherever these pages say `docker compose run --rm sherpa`, use `.venv/bin/sherpa`.
- Sherpa stops when you close the window. It keeps everything in a folder called `data`.

## When something doesn't work

Run `docker compose run --rm sherpa check` first. It tries each part and says which one is wrong.

| What you see | What to do |
|---|---|
| Slack refused the token | The two are easily swapped: `xapp-` is from Basic Information, `xoxb-` from Install App |
| `lacks` and the name of a permission | Reinstall the app: on its page, **Install App**, then **Reinstall to Workspace** |
| Ollama doesn't answer | Open Ollama. With Docker on Linux, see the end of step 4 |
| The model is right, but too slow | Try a smaller one, or a cloud service |
| Sherpa says nothing in Slack | `docker compose logs -f`, then write to it. If nothing appears, it isn't connected: run the check |
| "I'm still being set up" | Step 6 |
| It says it's paused | An AI or database at a new company was chosen. A coordinator presses **Allow** in Slack |
| It doesn't find what's in the handbook | A coordinator's Home tab lists what it has read. Does the PDF hold text, or pictures of it? |

## What next

- [Teach it how you do things, or give it new tools](plugins.md)
- [Look after it: backups, updates, going back](looking-after-it.md)
- [How it works](how-it-works.md)

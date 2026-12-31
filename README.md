# Sherpa

**A Slack bot that walks new nonprofit volunteers through onboarding.**

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![CI](https://github.com/theadityamittal/sherpa/actions/workflows/ci.yml/badge.svg)](https://github.com/theadityamittal/sherpa/actions)
![Coverage: 90%+](https://img.shields.io/badge/coverage-90%25%2B-brightgreen.svg)

The idea: when someone joins the workspace, Sherpa messages them, asks a few questions and builds a plan of 5 to 8 steps. Then it works through the plan with them, answering questions from the organization's own website, adding them to the right channels and booking their orientation meeting.

> **Status, December 30, 2026: repaired, not run live yet.** The full flow works in a test that walks one volunteer from install to a finished plan through the real Lambda code, with simulated AWS and stand-ins for Slack, Pinecone, Google and the model. It hasn't been deployed or tried with real volunteers since the repair. What changed and why is in [the design note](docs/design/core-repair.md).

The first version was a bot I built at [Changing the Present](https://changingthepresent.org), where it cut intern onboarding from about five days to two, across 15 interns. Sherpa is that idea being rebuilt so that any Slack workspace can run it.

## Why I built it

At Changing the Present, I watched the same onboarding happen differently every time depending on who was running it. New volunteers got inconsistent info, team leads repeated themselves constantly, and nobody knew who'd actually finished orientation. This is my attempt to fix that with a bot.

## How it's designed to work

```mermaid
flowchart LR
    A[Slack] --> B[Handler Lambda]
    B --> C[SQS FIFO queue]
    C --> D[Agent Lambda]
    D --> E[Search: Pinecone]
    D --> F[Channels: Slack API]
    D --> G[Meetings: Google Calendar]
    D --> H[Progress: DynamoDB]
    D --> A
```

1. An admin installs the bot and gives it the organization's website, which it reads and indexes.
2. A new volunteer joins, and the bot asks about their role and experience.
3. It writes a plan, then carries out each step with a small set of tools.
4. If the conversation changes direction, it replans the steps that are left and keeps the finished ones.

## Decisions worth a look

- **Slack gives you three seconds to reply.** The first Lambda only checks the request and puts it on a queue. The slow work happens in a second one.
- **Messages from one person stay in order.** The queue is SQS FIFO, ordered per user, and it drops repeated events.
- **A runaway agent can't run up the bill.** There's a budget per message, a daily limit per person, a monthly limit per workspace, and a switch that stops the bot when the AWS bill nears $5. The switch doesn't see what Gemini or Pinecone charge; the monthly limit estimates the Gemini part.
- **Answers come from the organization's own pages.** Every search gets a confidence score from similarity, number of matches, shared keywords and length. Below the mark, the model gets no text to work from and is told to say it doesn't know. The mark itself (0.3) is a starting guess that hasn't been tuned on real questions.
- **Workspaces never see each other's data.** Each has its own space in the database and the search index, and its tokens are encrypted with KMS.
- **Two models share the work.** Gemini 2.5 Flash Lite decides which tools to call, and Gemini 3.5 Flash Lite writes the reply.

I estimate it costs about $1 to $3 a month to run.

## Built with

Python 3.12, AWS Lambda, SQS FIFO, DynamoDB, KMS, AWS SAM, Google Gemini, Pinecone, Slack API, Google Calendar API, GitHub Actions. CI fails if test coverage drops below 90%.

## Run it yourself

```bash
# Install
pip install -e ".[dev]"

# Run tests (TDD, 90%+ coverage enforced)
pytest

# Lint + format + type check
ruff check src/ tests/
ruff format --check src/ tests/
mypy src/

# Pre-commit (runs all of the above + sam validate)
pre-commit run --all-files

# SAM build + validate
sam build
sam validate --template infra/template.yaml --lint

# Deploy (requires AWS credentials with deploy-policy.json)
sam deploy
```

After a deploy, open the `SlackInstallUrl` output to add the bot to a workspace. The Slack app needs the scopes listed in `src/slack/oauth.py`, including `channels:join`.

The hosted bot isn't ready for new workspaces, so there's no install button for now.

## Details

<details>
<summary><b>Architecture</b></summary>

```
                         ┌──────────────────────────────┐
                         │     API Gateway (REST)        │
                         │  6 routes (Slack + OAuth)     │
                         └──────┬───────────────┬───────┘
                                │               │
                     events/commands        OAuth callbacks
                                │               │
                                v               v
                         ┌────────────┐  ┌────────────┐  ┌────────────┐
                         │   Slack    │  │Slack OAuth │  │Google OAuth│
                         │  Handler   │  │  Lambda    │  │  Callback  │
                         │  Lambda    │  │            │  │  Lambda    │
                         └─────┬──────┘  └────────────┘  └────────────┘
                               │
                    signature verify
                    CPU filters +
                    concurrency guard
                    enqueue to SQS
                               │
                               v
                         ┌────────────┐       ┌────────────┐
                         │  SQS FIFO  │──────>│  SQS DLQ   │
                         │  Queue     │       │  (3 fails) │
                         └─────┬──────┘       └────────────┘
                               │
                               v
┌──────────────────────────────────────────────────────────────────┐
│                      Agent Worker Lambda                         │
│                                                                  │
│  Input Sanitizer + Token Budget Guard (worker middleware)         │
│                                                                  │
│  Orchestrator (Plan + ReAct + Tool Calling)                      │
│      │                                                           │
│      ├── create_plan ────────────────────────────> DynamoDB      │
│      ├── search_kb ──────────────────────────────> Pinecone      │
│      ├── send_message ───────────────────────────> Slack API     │
│      ├── assign_channel ─────────────────────────> Slack API     │
│      ├── calendar_event ─────────────────────────> Google Cal    │
│      └── manage_progress ────────────────────────> DynamoDB      │
│                                                                  │
│  LLM Router: 2.5 Flash Lite (reasoning) + 3.5 Flash Lite (gen)   │
│  Agent Middleware: turn budget, tool validator, output validator  │
└──────────────────────────────────────────────────────────────────┘

Supporting: DynamoDB (state) | S3 (docs) | Secrets Manager | CloudWatch
Scheduled: Health Check (daily) | Kill Switch (budget SNS)
```

### Lambda functions

There are six. Each has a single job.

| Lambda | Trigger | What it does |
|---|---|---|
| Slack Handler | API Gateway POST | Verifies signature, runs handler middleware, enqueues to SQS |
| Slack OAuth | API Gateway GET | Starts an install, then exchanges the auth code for a bot token and saves it to DynamoDB |
| Google OAuth | API Gateway GET | Exchanges the auth code for calendar tokens |
| Agent Worker | SQS FIFO | Runs worker middleware, processes the message, runs the orchestrator, replies in Slack. Raises on failure, so SQS retries it and then parks it in the dead-letter queue |
| Kill Switch | SNS (budget alarm) | Throttles API Gateway to zero, sets a DynamoDB flag that stops the bot |
| Health Check | EventBridge (daily 8am) | Pings the Pinecone index so it doesn't get paused for inactivity |

### Inbound middleware chain

Split between handler (fast, CPU-only) and worker (DynamoDB-heavy) to stay within Slack's 3-second timeout.

**Handler middleware** (runs in Slack Handler Lambda):

| # | Middleware | Cost | On failure |
|---|---|---|---|
| 1 | Signature Verification | CPU | Reject (forged request) |
| 2 | EventType Filter | CPU | Drop (unknown event types/subtypes) |
| 3 | Bot Filter | CPU | Drop (prevent self-loops + self-ID) |
| 4 | Empty Filter | CPU | Drop (blank messages, skipped for TEAM_JOIN) |
| 5 | Concurrency Guard | 1 DynamoDB write | "Still working on your previous message..." |

**Worker middleware** (runs in Agent Worker Lambda after SQS dequeue):

| # | Middleware | Cost | On failure |
|---|---|---|---|
| 6 | Input Sanitizer | CPU + conditional write | "I can only help with onboarding questions" (skipped for TEAM_JOIN) |
| 7 | Token Budget Guard | 2 DynamoDB reads | "Daily/monthly limit reached" |

### Agent orchestration

The agent uses a hybrid approach: Plan + ReAct + Tool Calling.

When someone joins, Sherpa greets them and asks for their role. Once the model knows it, it calls `create_plan`, and a planner prompt turns the conversation into 5 to 8 steps. Code, not the model, numbers the steps, keeps one in progress and stops a replan from touching finished ones.

Each message runs one loop: the reasoning model gets the plan, the last few messages and the tools as schemas, and calls tools until it has what it needs or the message's budget runs out. Tool errors go back to it. Then the second model writes the reply from the results.

Gemini 2.5 Flash Lite handles reasoning ("what should I do next?") and Gemini 3.5 Flash Lite handles generation ("write the response"). Reasoning runs up to three times per message, so it gets the cheaper model.

### Cost protection

Three layers, plus a last resort:

```
Layer 3: Workspace monthly cap ($5)     <- caps the estimated Gemini bill
  Layer 2: User daily cap (50 turns)    <- one user can't burn through it
    Layer 1: Per-turn budget            <- stops runaway agent loops

  + AWS Budget ($5) + Kill Switch       <- stops the bot (AWS spend only)
```

</details>

<details>
<summary><b>Tech stack</b></summary>

| Layer | Technology |
|---|---|
| Runtime | Python 3.12, AWS Lambda (arm64) |
| Infrastructure | AWS SAM / CloudFormation, GitHub Actions CI/CD |
| Queue | SQS FIFO (per-user ordering, event deduplication) |
| State | DynamoDB (single-table design, TTL policies) |
| LLM | Google Gemini (2.5 Flash Lite + 3.5 Flash Lite) via OpenAI-compatible SDK |
| Vector search | Pinecone (namespaces for multi-tenancy) |
| Storage | S3 (versioned raw HTML archive) |
| Secrets | AWS Secrets Manager (1 consolidated secret) + KMS |
| Monitoring | CloudWatch (logs, metrics, alarms) |
| Slack | slack-sdk, Events API, Block Kit, OAuth2 |
| Calendar | Google Calendar API, OAuth2 |
| Testing | pytest, moto, TDD, 90%+ coverage gate |
| Linting | ruff, mypy, pre-commit hooks |

</details>

<details>
<summary><b>What it costs to run</b></summary>

| Component | Cost |
|---|---|
| Lambda, API Gateway, SQS, DynamoDB, S3, CloudWatch, EventBridge, SNS | $0 (free tier) |
| Gemini (2.5 Flash Lite + 3.5 Flash Lite) | ~$0.50 - $2.00 |
| Secrets Manager (1 secret) + KMS | ~$0.50 |
| Pinecone, Google Calendar API, Slack Platform | $0 (free tiers) |
| Total | $1 - $3/month |

At 70% of $5 in AWS charges, AWS Budgets fires an SNS alarm and the Kill Switch Lambda throttles API Gateway to zero and sets a flag that makes the bot ignore new messages.

</details>

<details>
<summary><b>Database design</b></summary>

| pk | sk | What it stores | TTL |
|---|---|---|---|
| `WORKSPACE#{id}` | `CONFIG` | Org name, bot_user_id, channel mappings, calendar_enabled | -- |
| `WORKSPACE#{id}` | `SECRETS` | KMS-encrypted bot token and Google Calendar tokens | -- |
| `WORKSPACE#{id}` | `SETUP` | Setup state machine step, admin_user_id | 14 days |
| `WORKSPACE#{id}` | `PLAN#{user_id}` | Active onboarding plan + conversation context | 90 days |
| `WORKSPACE#{id}` | `COMPLETED#{user_id}` | Completion record (kept forever for audit) | Never |
| `WORKSPACE#{id}` | `USAGE#{user_id}#{date}` | Per-user daily turn count | 7 days |
| `WORKSPACE#{id}` | `USAGE#{yyyy-mm}` | Per-workspace monthly estimated cost | 30 days |
| `WORKSPACE#{id}` | `LOCK#{user_id}` | Processing lock (prevents duplicate work) | 15 seconds |
| `SYSTEM` | `KILL_SWITCH` | Global kill switch flag | -- |
| `SECURITY` | `INJECTION#{ts}` | Logged injection attempts | 90 days |

</details>

<details>
<summary><b>Security</b></summary>

Every request gets its Slack signature verified (HMAC-SHA256). Slack and Google sign-ins carry a signed state that expires, and a Slack install has to finish in the browser that started it. Common prompt injection phrases are caught by regex patterns in the Input Sanitizer middleware, refused and logged to DynamoDB. On the output side, a validator replaces empty replies and cuts very long ones; it doesn't check what a reply says.

Tool calls are checked against a list of allowed names and a limit per message. The bot can only add someone to a channel the admin mapped, and a calendar event only invites the volunteer. Each Lambda function has its own least-privilege IAM role. App secrets live in Secrets Manager (1 consolidated secret); per-workspace bot tokens are KMS-encrypted in DynamoDB. DynamoDB is encrypted at rest.

There's no VPC. Every external service (Slack, Pinecone, Google Calendar) talks over HTTPS with API keys or OAuth. Adding a VPC would mean a NAT Gateway at $32/month just so Lambda can reach the internet, which buys nothing here.

</details>

<details>
<summary><b>Project structure</b></summary>

```
sherpa/
├── src/
│   ├── config/
│   │   └── settings.py              # Pydantic Settings, env-based config
│   ├── slack/
│   │   ├── handler.py               # Slack Handler Lambda (events + commands + interactions)
│   │   ├── oauth.py                 # Slack OAuth Lambda
│   │   ├── models.py                # Frozen dataclasses (SlackEvent, SlackCommand, SQSMessage)
│   │   ├── signature.py             # HMAC-SHA256 signature verification
│   │   ├── client.py                # Slack API wrapper
│   │   ├── commands.py              # Slash command handlers
│   │   ├── queue.py                # SQS message enqueue (shared by handler and commands)
│   │   └── blocks.py                # Block Kit message builders
│   ├── middleware/
│   │   ├── inbound/                 # Handler: EventTypeFilter, BotFilter, EmptyFilter, ConcurrencyGuard
│   │   │                            # Worker: InputSanitizer, TokenBudgetGuard
│   │   └── agent/                   # Per-LLM-call: output validator, tool validator, turn budget
│   ├── agent/
│   │   ├── worker.py                # Agent Worker Lambda
│   │   ├── orchestrator.py          # Plan + ReAct + Tool Calling engine
│   │   ├── greeting.py              # First message to a new member, and starting over
│   │   ├── planning.py              # Rules every plan has to follow
│   │   ├── tools/                   # create_plan, search_kb, send_message, assign_channel, calendar_event, manage_progress
│   │   └── prompts/                 # System, planner, and responder prompts
│   ├── rag/
│   │   ├── pipeline.py              # Scrape -> S3 -> chunk -> embed -> Pinecone
│   │   ├── vectorstore.py           # Pinecone client (namespaces per workspace)
│   │   ├── chunker.py               # Document chunking with overlap
│   │   ├── confidence.py            # 4-factor confidence scoring
│   │   ├── scraper.py               # Web scraper (robots.txt check not built yet)
│   │   └── storage.py               # S3 raw HTML + manifest storage
│   ├── llm/
│   │   ├── provider.py              # LLM provider interface
│   │   ├── gemini.py                # Gemini provider, with tool calls
│   │   ├── router.py                # Model router + cost tracking
│   │   └── fallback.py              # Fallback chain
│   ├── state/
│   │   ├── dynamo.py                # DynamoDB single-table operations
│   │   ├── models.py                # Frozen dataclasses (Plan, Steps, Usage, WorkspaceConfig)
│   │   └── ttl.py                   # TTL policies (15s locks, 90d plans, permanent completions)
│   ├── security/
│   │   ├── crypto.py                # KMS field-level encryption (bot tokens)
│   │   └── oauth_state.py           # Signed state for the Slack and Google sign-ins
│   ├── gcal/
│   │   ├── callback.py              # Google OAuth Callback Lambda
│   │   ├── client.py                # Google Calendar API client
│   │   └── oauth.py                 # Google OAuth flow helpers
│   └── admin/
│       ├── kill_switch.py           # Kill Switch Lambda (SNS -> disable API Gateway)
│       ├── kill_switch_check.py     # Kill switch check with local cache
│       ├── health_check.py          # Pinecone health check Lambda (daily cron)
│       └── setup.py                 # Workspace setup state machine
├── tests/
│   ├── unit/                        # Per-module unit tests
│   ├── integration/                 # Mocked AWS integration tests
│   ├── e2e/                         # End-to-end tests (live infrastructure)
│   └── conftest.py                  # Shared fixtures
├── infra/
│   └── template.yaml                # SAM template (AWS resources)
├── .github/workflows/
│   ├── ci.yml                       # Orchestrator (calls unit, integration, check, deploy, e2e)
│   ├── ci-unit.yml                  # Unit tests + coverage gate
│   ├── ci-integration.yml           # Integration tests
│   ├── ci-check.yml                 # Lint, format, type check, SAM validate
│   ├── deploy.yml                   # SAM deploy via OIDC
│   └── ci-e2e.yml                   # End-to-end tests (post-deploy)
├── .pre-commit-config.yaml          # ruff, ruff-format, mypy, pytest, sam-validate
├── samconfig.toml
└── pyproject.toml
```

</details>

<details>
<summary><b>CI/CD</b></summary>

GitHub Actions runs on every push and PR. The orchestrator workflow (`ci.yml`) calls four reusable workflows in parallel: unit tests with coverage gate, integration tests, lint/format/type check with SAM validation. Merges to `main` trigger a SAM deploy via OIDC followed by end-to-end tests, but only if you've set the `DEPLOY_ENABLED` repo variable (so it won't surprise you).

</details>

## Author

[Aditya Mittal](https://www.adityamittal.live/)

## License

MIT

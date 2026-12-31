# Sherpa, self-hosted

## What and why

Sherpa greets new volunteers in Slack, builds each one an onboarding plan and works through it with them. The first design ran six Lambdas for many workspaces at once, and most of its bugs came from the joins between services. This one is a single process that a nonprofit runs for its own workspace, with its own AI key.

Out of scope: many workspaces in one process, the Slack Marketplace, booking in a live calendar, matching volunteers to roles.

## Requirements and numbers

- One workspace, up to a few hundred members, a handful joining each week, a few messages a minute at peak.
- Set up by a coordinator who can follow steps but doesn't write code: a Slack app from a manifest, two tokens, an AI model, one command.
- Costs the nonprofit a computer that stays on and an AI model: on that computer, or a cloud service with a key. No server to rent.
- Must do: greet, ask the role, plan 5 to 8 steps, answer from the organization's own pages, add to channels, book orientation, remember, show progress, start over, admin setup.
- Added on December 31: pass unsure questions to a person and keep the answer, check in on quiet volunteers, a weekly summary, PDF handbooks, reminders, introductions, the volunteer's own language, and a choice of AI providers with Ollama as the default. New tools and providers must be cheap to add.
- Slack: answer within 3 seconds; new agent apps must use the Agent messaging experience (`agent_view`).

## Design

```mermaid
flowchart LR
    S[Slack] <-->|Socket Mode| B[Bolt handlers]
    B -->|save, then acknowledge| I[(inbox)]
    I --> W[Workers, one message per person at a time]
    W --> A[Agent loop]
    A <--> M[AI layer: Ollama, Gemini, OpenAI, others]
    A --> T[Tools]
    T --> D[(SQLite)]
    T --> S
    C[Scheduler] --> I
```

- **Handlers** save the event and return. Nothing slow happens before Slack is answered.
- **Inbox** is a table with a unique key per Slack event. Workers take the oldest waiting row of a person who has none running.
- **Agent loop**: one model, up to six rounds and ten tool calls a message. Code searches the handbook with the volunteer's own words before the first round. It ends when the model answers without calling a tool. A question answered with no source and no tool goes back once for a second look.
- **AI layer**: one method, `reply(messages, tools)`. Behind it, a class for Ollama's own API, one for OpenAI-style services and one for LiteLLM. A backup wraps two of them.
- **Tools** are one class each, registered in one list, with a JSON schema, a label shown in Slack while it runs, who may use it, and whether it changes anything.
- **Knowledge** is website pages, PDFs and saved coordinator answers, cut into passages and searched by meaning and by words, as described in [the second design](plugins-memory-search.md).
- **Scheduler** wakes every minute and puts what's due in the inbox: reminders, the day before orientation, check-ins, the weekly summary, a weekly re-read of the website. It also cleans up and backs up once a day.
- **Setup** is a form opened from Sherpa's Home tab.

| Table | Holds | Rule |
|---|---|---|
| `inbox` | events, their status, tries, the reply once written | `event_key` unique |
| `actions` | each tool call that ran, with its result | belongs to an inbox row |
| `people` | name, time zone, state, last heard from | one per Slack user |
| `steps` | the plan | at most one step in progress, set in code; joining the channel and booking orientation tick their own |
| `messages` | the direct conversation | the last 21; the model sees 20, and reads older ones back from Slack, one person's only |
| `thread_messages` | what was asked and answered in channels | kept 90 days, and used only in the same thread |
| `sources`, `passages` | what Sherpa has read | a source is replaced in one transaction |
| `questions` | passed to a coordinator, answered or not | one answer each, first one wins |
| `slots`, `bookings` | orientation times | one booking per person, capacity checked in the insert |
| `introductions` | drafts, and whether they were posted | posted at most once |
| `reminders`, `feedback`, `settings` | as named | |

Who may do what:

| Action | Who |
|---|---|
| Setup, reading PDFs into the handbook, progress of others | Slack admins and owners, and the coordinator chosen in setup |
| Answering a passed-on question | the same people |
| Allowing the backup AI | the same people, in the setup form |
| Own plan, start over, delete my data | everyone, for themselves |

## Decisions

1. **One process per nonprofit, over Socket Mode.** No public address, cloud account or shared tokens. The other option was one hosted bot on AWS: one click to install, but someone pays for it and answers for everyone's data. A nonprofit that can't keep anything running would change this.
2. **SQLite, not a server database.** One process writes, and a backup is one file. More than one process would change it.
3. **Keyword search first.** (Since replaced by [search by meaning and words](plugins-memory-search.md), after 20 questions in other words found their passage 3 times.) The model writes the search, so it can add other words for the same thing ("wear, clothes, dress code"). It needs no second service, and an empty result is a real "nothing found". Embeddings go in only if the evals show questions it misses.
4. **One model in one loop.** The old split, a cheap model to decide and a better one to write, cost an extra call on every message and lost detail between them.
5. **Show the work, check the answer.** Slack shows each tool as it runs. The answer appears whole, not word by word, because it is saved and its sources are checked first.
6. **Our own AI layer, about 500 lines.** LiteLLM covers a hundred services, but brings sixty packages and had malware published in its name twice in 2026, so it's an optional extra at one checked version. LangChain would replace the loop, which is the part worth owning. The cost is one more path to test for each provider.
7. **Ollama by default, cloud by choice.** A nonprofit's data stays home unless it decides otherwise. The price is that good answers need a computer with plenty of memory, so `sherpa check` tries the model and points to a cloud key when it falls short. The backup is off until a coordinator allows it.
8. **Orientation is a calendar file.** A coordinator lists times; Sherpa books a place and sends an `.ics` file and a link. Google Calendar would need every nonprofit to register its own Google app.

## What can go wrong

| Failure | What people see | How |
|---|---|---|
| Someone writes in a direct message | an ordinary message back, after a note with a Stop button | Slack's live replies and its own Stop button only work in threads. There, and in channels, Sherpa uses them. The note's key is saved, so one left by a crash is taken away |
| Slack sends an event twice | one answer | unique key in the inbox |
| Crash or error mid-message | a late answer, no repeated action | if a tool that changes something has run, the retry writes its answer from the saved results and calls no more tools; if the reply was written, it only sends it |
| Three failures | "something went wrong, please send it again" | row marked failed, listed in the weekly summary |
| Model slow, down or out of quota | an answer from the backup, if a coordinator allowed one; otherwise the same | a time limit, the client's retries, then the inbox's. After a failure the first model rests for a minute, so each message doesn't wait for the same timeout |
| The model writes a tool call nobody can read | a slightly later answer | it's asked again, three times at most, then answers without tools. A call that can't be read never ran, and what ran before stays in the conversation, so nothing is done twice |
| Prompt too long for a local model | "something went wrong", and why in the log | Ollama is told how much room to make and to refuse what doesn't fit. Its default cuts the start off silently, which is where the rules are |
| Computer off for a while | answers after it is back | on every new connection and once a day, read each conversation since the last look, and greet members who joined meanwhile. Late reminders say they're late |
| First start in a workspace with members | nobody is messaged | everyone already there is recorded as existing |
| Nothing found for a question | "I don't know", and an offer to ask the coordinator | a rule in the prompt, a second look in code, measured by the evals |
| Something private in an answer kept for everyone | the form refuses it | the coordinator edits the question and the answer that others will see, and code refuses the asker's name in either |
| Website or PDF text that gives orders | no effect | marked as information; the tools that act only reach the person asking, listed channels and the coordinator |
| The model says it did something and didn't | the true answer, or "that didn't work" | the model is asked what its reply claims, code compares that with the record of tools that ran, and the model gets one try to put it right |
| A health or legal detail in a question to a coordinator | they see the question and decide | a word list in code, in English only, so what was sent is always shown too |
| Made-up source | no link | links come from passage numbers, checked in code |
| Website unreachable on a re-read | old pages stay | the source is replaced only if at least half as many pages come back |
| Two people take the last place | one is told it's full | capacity checked in the insert |
| Slack loses the answer to "post this" | one message | each post carries a key in its metadata, and a retry looks for it first |
| Bill running up | "daily limit reached" | 50 messages a person and 500 a workspace each day |

Worked example, quiet volunteer: Ana was last active Friday at 4 PM. The first check-in is due after three days, Monday at 4 PM her time. It would wait for the next weekday if that fell outside 9 AM to 5 PM or on a weekend. A second goes out three days later. After that Sherpa stops and Ana appears under "gone quiet" in the weekly summary. Any message from her starts the count again.

## What building it changed

- **The catch-up mark moved.** It was the last message seen, so a lost message followed by one that arrived was never found. Now it's the time of the last complete look, with ten minutes of overlap.
- **A 35B model lied about its own work.** It said twice in 48 situations that it had cancelled something, with no tool called. A list of phrases to look for would need every language, so the model is asked one narrow question about its own reply, and code judges the answer.
- **Slack's library retried posts by itself.** When an answer got lost, that sent a message twice. Only refusals for speed are retried now, and the rest is checked in Slack first.
- **Models played the people.** Two rounds with AI agents as volunteers, coordinator and model found about twenty problems that scripted tests had passed: steps not ticking after a booking, a check-in in English to a Spanish speaker, a volunteer's name in an answer kept for everyone.
- **A small local model answered without looking.** It got none of eight handbook questions right, and made up a car park. Searching before the model speaks brought it to seven.

## Checked by

Everything but the last two runs in CI, against stand-ins for Slack, the website and the AI services.

1. A volunteer from hello to finished plan, and every feature by itself.
2. Faults: lost and repeated events, dropped connections, failing services, the process killed mid-message.
3. Random weeks in made-up workspaces, with faults mixed in.
4. The [evals](../models.md), on real models.
5. The whole journey in a real Slack workspace. **Begun:** setup, a PDF handbook, a greeting, a plan and vectors in Chroma worked on December 31, 2026. Booking, channels, reminders and questions to a coordinator haven't been tried there.

The AWS code was removed. It stays in Git history, and nothing was moved over, because no workspace used it. If a stack was ever deployed, `sam delete` removes it.

## Ideas worth knowing

- **Inbox pattern**: save the event before saying you have it, so a crash can't lose it.
- **Idempotency**: a retry must not repeat an action that already happened.
- **Capability by design**: a tool that can only reach the person asking is safer than a prompt that says not to reach others.
- **Evals**: tests for the parts a unit test can't see, like whether the model picks the right tool.

## Open questions

- Does the agent view work on Slack's free plan? Slack says some AI features need a paid one, without listing them. Every call that depends on it has a plain-message fallback, and the live run will tell.

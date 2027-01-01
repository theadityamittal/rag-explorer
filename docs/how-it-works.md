# How Sherpa works

What happens between a volunteer's message and the answer, and why it's built this way.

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

## One message, step by step

Ana writes "where do I leave my car on Saturday?"

1. **Slack sends it** over the connection that Sherpa opened. Sherpa saves it to its inbox and only then tells Slack it has arrived, well within the three seconds Slack allows.
2. **A worker takes it.** One message per person at a time, so two quick ones can't cross.
3. **Code searches the handbook** with her words, before the model says anything. By meaning, "leave my car" is close to the page on parking. By words alone it wouldn't be.
4. **The model gets** her message, the last ones between them, her plan, what Sherpa remembers about her, the pages found and the tools it may use. It answers, or asks for a tool first: at most ten calls and six rounds.
5. **Code runs the tools,** for Ana and nobody else, and writes down each one that changes something before it runs.
6. **The answer is checked.** Pages it names are turned into real links, web addresses it made up are taken out, and anything it says it did is compared with what was done.
7. **It's posted once.** If the connection drops at that moment, Sherpa looks in Slack before it tries again.

If the handbook has no answer, she reads that, with an offer to ask the coordinator. The coordinator's answer comes back to her, and is kept for everyone if they tick that.

A clock wakes up every minute for whatever isn't an answer: reminders, check-ins, the Monday summary, reading the website again, backups.

## Why it's built this way

- **Nothing is lost and nothing happens twice.** Slack wants an answer within three seconds, so an event is saved before it's acknowledged and worked on afterwards. Every tool call that changes something is written down first. If the program dies halfway, the retry finishes from those notes instead of doing it again, and a message whose fate is unknown is looked up in Slack before it's resent.
- **The model proposes, code decides.** The model picks the tools and writes the words. Code keeps the rules: one step in progress, who may do what, how many places are left. A tool always acts for the person who's writing, so no wording can make it act for someone else.
- **Every question is looked up before the model speaks.** Small models like to answer from thin air. So code searches the handbook for each message first, and an answer that names no source is sent back once to look again. On one small model this took handbook questions from 0 to 7 of 8 right.
- **It can't claim what it didn't do.** Models sometimes write "I've cancelled your orientation" and never call the tool. So before a reply goes out, the model is asked which actions that reply says are done, in whatever language it's in, and code compares the answer with the record. A false claim goes back once to be put right. If it's still there, the volunteer reads that it didn't work. This costs one short extra request per message. The model that wrote the reply also does the reading, so it isn't a second opinion. What decides is the record.
- **A new model proves itself first.** See [changing the model](#changing-the-model).
- **Private details wait for a yes.** If a question for a coordinator has the volunteer's name or a health, money or legal detail in it, the model must reword it. If the detail has to stay, the volunteer sees the question first and decides. The word list is English and won't catch everything, so they're also shown the exact words that were sent.
- **Sources are checked.** The model points to passages by number. Their links are filled in by code, and a web address that wasn't in what the model read is taken out.
- **Search by meaning still knows when to say "I don't know".** Meaning always finds something, so a score has to say how good it is. No fixed number fits every handbook and model. So after reading a handbook, Sherpa searches it for 20 questions that no handbook answers, and learns how near a wrong passage comes. What isn't nearer is left out, or marked for the model as only related.
- **Vectors are a copy.** One step makes them match the passages. So adding, deleting, a new model, another database and an emptied one are all the same code, and a search never shows a page that's gone.
- **A plugin runs at most once, after a Yes that code asks for.** The card is written by code, not by the model. The call is noted before it's made, and one that was cut short is reported, not repeated.
- **Any model, one small interface.** The agent knows one method, `reply(messages, tools)`. Each provider is a short class behind it. Ollama gets its own, because its OpenAI-style address can't say how long a prompt may be, and cuts off what doesn't fit without saying so.
- **One program and one file.** An earlier design ran on six AWS Lambda functions for many workspaces at once. Most of its bugs were in the joins between them. It's still in this repository's history.

## Changing the model

The settings name another model and Sherpa starts again. What happens then:

1. **The old one goes on answering.** If the new one belongs to another company, it gets nothing until a coordinator allows that company in Slack.
2. **The new one takes the test** in the background, in gaps between people's messages: 51 made-up situations, 131 sample replies for the check on claims, and the questions that a coordinator picked from your own handbook.
3. **If it passes, it takes over.** If it doesn't, a coordinator reads in Slack what went wrong, and can test it again or use it anyway.

All of it is marked by code: which tools ran, with what, whether a fact from the handbook is in the answer, whether a page is named. No second model is needed.

**Your own questions.** On the Home tab, a coordinator presses "Add our own questions". The model in use suggests up to eight, each with an answer that code has found on the page word for word. The coordinator unticks the ones that are wrong. A new model has to get at least four in five of the rest right. If a page goes, its questions are left out, and the result says so. To test the model you already use, press "Test the AI".

**With a free key** the service may refuse to go on, for a minute or for the day. Sherpa slows down to what gets through. If that isn't enough, or the service is down, it pauses the test, tells a coordinator why in the service's own words, and goes on every hour where it was. The answers it has are kept, so a test can take a day and nobody has to watch it. After two days without a single new answer it stops trying.

**What it doesn't do.** It doesn't judge the answers that volunteers get from day to day. Volunteers can rate those, and the Monday summary counts the ratings. It also can't tell when a service changes a model and keeps its name, or when Ollama downloads a newer version under the same one. "Test the AI" is for that.

**When the old one can't go on.** The first start after an update from a version without this test takes the model in the settings as the one in use. So update first, and change the model after that. Sherpa never saves a key anywhere but in your settings. So if the old model needs a key that's no longer there, the new one answers from the start, and the test only reports. If the old one breaks down during the test, the new one answers meanwhile. One that failed the test doesn't.

## Reading on

Two design notes have the full reasoning, with what can go wrong and what happens then: [the program itself](design/self-hosted.md), and [search, memory and plugins](design/plugins-memory-search.md). How it's tested is in [the README](../README.md#how-its-tested).

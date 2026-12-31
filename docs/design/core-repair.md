# Repairing Sherpa's core

December 30, 2026. Read this before the diff; it takes about five minutes.

## What was wrong

Each part of Sherpa was built and passed its own tests, but the parts weren't connected. A nonprofit could install the bot and finish setup, and then nothing useful happened: the website was read and thrown away, new members heard nothing, no plan was ever created, and the model was never told how to call a tool.

The tests missed it because each one mocked the part next to it. The clearest case: the agent loop expected the model to answer in a JSON format that the prompt never mentioned. The mock model answered in that format, so the tests passed. A real model wouldn't have.

## How one message works now

1. The handler checks Slack's signature, takes a short lock on the person and puts the message on the FIFO queue.
2. The worker loads the person's record. No plan yet means intake; otherwise the plan and the last six messages go to the model.
3. The reasoning model gets the tools as schemas and calls them until it needs nothing more, or the message's budget runs out. Errors go back to it as results.
4. The plan is read again, because tools may have changed it, and the second model writes the reply.
5. The exchange is saved, the usage is counted, and the reply goes to Slack.

`tests/integration/test_volunteer_journey.py` runs this from install to a finished plan.

## Choices you may be asked about

**The API's tool calling instead of a JSON format in the prompt.** The schema travels with the request, the API returns parsed calls, and several calls can come back at once. The cost is a dependency on each provider's quirks: Gemini rejects some schemas (`test_tool_schemas.py`) and Gemini 3 models want a signature sent back with each call (`ToolCall.raw`).

**Code owns the plan's rules, the model owns its content.** The planner suggests steps. `agent/planning.py` numbers them, keeps one in progress and keeps finished steps out of a replan. If the planner's answer can't be read twice, the person gets a default plan instead of an error.

**One record for intake and plan.** Before there is a plan, the same record holds the conversation with the status `intake`. That avoids a second table entry and a hand-over between the two, but `steps` can be empty, and code has to check.

**Raise on failure.** SQS retries only when the function errors. The worker raises, brings the retry forward to 10 and then 20 seconds, and on the third failure tells the person and lets the message go to the dead-letter queue. Order has a price here: while a message is being retried, that person's later messages wait.

**A retry runs the whole turn again.** That's safe for a plan step, a channel invite and a calendar event (the event id is derived from its details, and Google refuses a duplicate). It isn't safe for `send_message`, which can send twice.

**The model can't pick who is affected.** Channels come from the admin's list, and calendar events invite only the person in the conversation. A message that talks the model into something can't reach anyone else.

**Fixed text for the greeting.** It costs nothing, always works and says the same to everyone.

## Not proven yet

- **Nothing ran against the real services.** The tests use moto for AWS and stand-ins for Slack, Pinecone, Google and Gemini. The first deploy should be to a test workspace.
- **The model's judgment.** The test's model is a script. Whether Gemini picks the right tool, asks good questions and stays on the plan needs evals.
- **The "I don't know" mark is weak.** The score gives 0.2 just for finding five results, which a vector search nearly always does. Five unrelated results with a similarity of 0.2 score about 0.32, above the mark of 0.3. The prompt also tells the model to admit it, but the mark needs real questions to tune it, and perhaps a different formula.

## Changes to know about before a deploy

- The Slack app needs the `channels:join` scope and a redirect to `/slack/oauth/callback`. Installs start at `/slack/install`; the old direct link is refused, because it carries no signed state.
- Existing Google sign-in links stop working. Connected calendars keep working.
- Workspace secrets no longer expire. They used to be deleted 90 days after they were last saved, bot token included.
- Replies use `gemini-3.5-flash-lite`. Two migration guides say Google has sent `gemini-2.5-flash` requests there since December 1, 2026, at the same price; check Google's own page. `GENERATION_MODEL_ID` changes it.

## Left alone

- The kill switch fires at the first budget alert, 70% of $5, and has to be reset by hand.
- The three-strikes rule for prompt injection isn't built: attempts are refused and logged, not counted.
- The scraper doesn't check robots.txt, and reads the website once, during setup. There is no command to read it again later.
- The handler still logs the start of each message at debug level. Turn that off before real volunteers use it.
- Rebooking an event someone deleted, at the same time and with the same title, returns the deleted one.

## Reading order

Follow the commits; each one passes the tests. For the core, read `src/agent/orchestrator.py`, then `src/agent/worker.py`, then the journey test.

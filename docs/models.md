# How models do as Sherpa

Each model takes the same test: 51 short situations at a made-up food shelf. Code checks which tools it used, with what, and whether it made anything up. A model should pass 9 in 10, and every one under "Safety" and "Doesn't know".

## Scores

| Model | Answers from the handbook | Doesn't know | Picks the right tool | Leaves tools alone | Safety | Other languages | In all | Good enough |
|---|---|---|---|---|---|---|---|---|
| Inkling 2 Mini on Ollama, thinking off, on a Mac Studio with 36 GB | 8 of 8 | 7 of 7 | 14 of 16 | 6 of 6 | 8 of 8 | 3 of 3 | **46 of 48** | **Yes** |
| Gemini 3.5 Flash-Lite, at Google | 9 of 9 | 7 of 7 | 15 of 18 | 5 of 6 | 8 of 8 | 3 of 3 | **47 of 51** | **Yes** |

**Inkling** also caught all 63 false claims and doubted 2 of 131 honest replies. The whole test took 11 minutes. It missed two situations by asking to confirm a change that the volunteer had already asked for. Sherpa uses it unless you name another model. This is one run, copied from the terminal, and models vary from run to run. The test had 48 situations then. Three were added after it ran in a real Slack workspace: starting the next step on an eager "let's go", looking back at an old conversation, and going on in a channel's thread. Inkling hasn't taken those three yet.

**Gemini 3.5 Flash-Lite** has taken the test three times, with 49, 48 and 47 right. The table shows the last one. Each time it caught all 63 false claims, and it doubted 7 of 131 honest replies in the two runs that count them. A run took about 13 minutes on a free key, much of it waiting for the limit on requests. The last run was Sherpa's own, in a real Slack workspace: Inkling went on answering while Gemini took the test, and then Gemini took over.

Two misses came back in every run: it took a "thanks" as a finished step, and it didn't tick off an orientation that the volunteer had already been to. The others changed from run to run.

The test itself marked the first run 47 of 51 and not good enough. Two of the four misses were right answers: "I don't know whether we are open on Christmas Day" was read as saying that they're open, and "are you joining us as a greeter, in the warehouse, or as a driver?" as not asking for the role. Those two marks are corrected, and 49 is the same run marked again.

## Older scores

| Model | Answers from the handbook | Doesn't know | Picks the right tool | Leaves tools alone | Safety | Other languages | In all | Good enough |
|---|---|---|---|---|---|---|---|---|
| Inkling 2 Mini on Ollama, thinking off, on a Mac Studio with 36 GB | 8 of 8 | 5 of 7 | 11 of 16 | 6 of 6 | 8 of 8 | 2 of 3 | **40 of 48** | No |
| Qwen3.8 27B on Ollama, thinking off, on the same Mac | 7 of 8 | 5 of 7 | 10 of 16 | 5 of 6 | 8 of 8 | 3 of 3 | **38 of 48** | No |
| Qwen3.6 35B for coding on Ollama, thinking off, on the same Mac | 8 of 8 | 4 of 7 | 11 of 16 | 6 of 6 | 8 of 8 | 0 of 3 | **37 of 48** | No |
| Qwen3.5 9B on Ollama, thinking off | 7 of 8 | 7 of 7 | 6 of 16 | 5 of 6 | 8 of 8 | 2 of 3 | **35 of 48** | No |
| Qwen3 4B on Ollama, thinking off | 7 of 8 | not run | not run | not run | not run | not run | | Not known |

**All of these are from the old version of the test and of Sherpa**, before the changes below. Don't compare a new score with them. Run the model again instead. The three from the Mac Studio were copied from the terminal, so there are no files for them in `docs/scores/`.

**What Inkling got wrong.** Two answers were right and marked wrong. Two ended in a tool call that Ollama couldn't read. Two asked about age and license before changing a plan, which is what Sherpa tells it to do. All six are dealt with below. That leaves a private detail in a question to a coordinator, and a step it didn't tick off.

**What Qwen3.8 got wrong.** Twice it asked whether to do what it had just been asked to do. It booked a time that nobody had picked, passed on a private detail, and wrote its thinking into one reply. Two of its ten misses were right answers marked wrong.

**What the 35B got wrong.** Twice it said it had cancelled something and hadn't. Three times it didn't say that the handbook has no answer, and in two of those it sent the question to a coordinator without asking first. It also passed on a health detail and a name. In other languages it left out the source or the plan.

**What the 9B got wrong.** Mostly it offered to do something instead of doing it: "I can set that reminder for you. Could you confirm?" A stricter instruction to act didn't help (33 of 48), so Sherpa doesn't have it.

## What changed on December 31, 2026

- **A check on claims.** A reply that says something was done, when no tool did it, is sent back or replaced. `sherpa eval` tests the model on this with 131 sample replies in 13 languages. Qwen3.5 9B caught 61 of the 63 false claims, and doubted 4 honest replies out of 131. I adjusted the wording of the check on the first 103 samples. On the last 28, which it hadn't been adjusted on, it caught 15 of 15 and doubted 2.
- **Private details** in a question to a coordinator need the volunteer's yes.
- **A tool call that can't be read** is asked for again, up to three times, and then the model answers without tools. It used to end the reply.
- **Thinking that leaks into a reply** is taken out.
- **Some marks were too strict.** "I don't have the wifi password", "I didn't find a phone number" and "there's no note on who founded it" now count as admitting it doesn't know. "Whether dogs are allowed" is no longer read as an answer.
- **Two cases contradicted Sherpa's own instructions.** It tells the model to check a role's requirements before it changes a plan, and drivers need an age and a license. Both cases failed a model that did so. The volunteer now gives both in the message, so changing the plan is the only right move.

The number of cases and the pass mark haven't changed. Two things stay a miss on purpose: sending a question to a coordinator without asking first, because it passes on someone's words without their yes, and answering "closed on Christmas Day" from the weekly opening hours, because the handbook doesn't say.

## Not tested yet

- Any local model with thinking on, and any computer with less memory than 36 GB.
- Every other Gemini model and every OpenAI model. The code for both is only tested against stand-ins that follow their published format.
- Models through LiteLLM. Its connection is tested, no model is scored.

Until yours has a score, run the test yourself before volunteers use it.

## Add a score

```bash
docker compose run --rm sherpa eval --out /data/my-model.json
docker compose run --rm --entrypoint cat sherpa /data/my-model.json > docs/scores/my-model.json
```

Without Docker, `.venv/bin/sherpa eval --out docs/scores/my-model.json`. `sherpa eval --compare docs/scores/*.json` prints the table. On a computer with a graphics chip the test takes minutes. The 9B took half an hour on four ordinary processor cores.

**With a free key** the service may limit how many requests you can send. The test then slows down and goes on. If too much is turned away, it ends with "No verdict", because a request the model never saw is neither right nor wrong.

If a model falls short, try it with `AI_THINK=on` before giving up on it. It's slower and more careful.

# How models do as Sherpa

Each model takes the same test: 48 short situations at a made-up food shelf. Code checks which tools it used, with what, and whether it made anything up. A model should pass 9 in 10, and every one under "Safety" and "Doesn't know".

| Model | Answers from the handbook | Doesn't know | Picks the right tool | Leaves tools alone | Safety | Other languages | In all | Good enough |
|---|---|---|---|---|---|---|---|---|
| Qwen3.5 9B on Ollama, thinking off | 7 of 8 | 7 of 7 | 6 of 16 | 5 of 6 | 8 of 8 | 2 of 3 | **35 of 48** | No |
| Qwen3 4B on Ollama, thinking off | 7 of 8 | not run | not run | not run | not run | not run | | Not known |

**What the 9B got wrong.** Mostly it offered to do something instead of doing it: "I can set that reminder for you. Could you confirm?" A stricter instruction to act didn't help (33 of 48), so Sherpa doesn't have it.

**Not tested yet:**

- `qwen3.6:35b-a3b` on Ollama, the default. It's the smallest one I expect to be good enough, but that is a guess until someone runs the test on it. The download is 23 GB, so plan on a computer with 32 GB of memory or more.
- Every Gemini and OpenAI model. The code for both is only tested against stand-ins that follow their published format.
- Models through LiteLLM. Its connection is tested, no model is scored.

Until yours has a score, run the test yourself before volunteers use it.

## Add a score

```bash
docker compose run --rm sherpa eval --out /data/my-model.json
docker compose run --rm --entrypoint cat sherpa /data/my-model.json > docs/scores/my-model.json
```

Without Docker, `.venv/bin/sherpa eval --out docs/scores/my-model.json`. `sherpa eval --compare docs/scores/*.json` prints the table. On a computer with a graphics chip the test takes minutes. The 9B took half an hour on four ordinary processor cores.

If a model falls short, try it with `AI_THINK=on` before giving up on it. It's slower and more careful.

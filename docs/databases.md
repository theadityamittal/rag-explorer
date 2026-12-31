# Where Sherpa keeps things

You don't need a database to run Sherpa. If you have one you like, its search can use it.

| What | Where |
|---|---|
| Plans, bookings, reminders, the text of your handbook, the few facts it noted about people | Sherpa's own file, always |
| The last 21 messages with each person | Sherpa's own file |
| Older direct messages | Slack. Sherpa reads them back when they matter and keeps no copy |
| The files people send | Slack. Sherpa keeps the text of a PDF handbook |
| Vectors, the numbers that search by meaning goes by | one of the four places below |

Sherpa's own file is `data/sherpa.db`, or in the `data` volume with Docker. It holds everything that must survive a crash together, which is why it doesn't move.

## Choosing a place for the vectors

| | Choose it if | You need |
|---|---|---|
| **Sherpa's own file** (the default) | you have no reason to choose another. Good up to about 50,000 passages, far more than one handbook | nothing |
| **Chroma** | you want a separate database on the same computer, for free, or run one already | Docker, or a second window that stays open |
| **Qdrant** | you run one, or use its cloud | its address, and a key if it has one |
| **Postgres** with pgvector | you run Postgres already | its address, and the right to add the `vector` extension if it isn't there |

All four pass the same tests and find the same passages. Another place doesn't make the answers better.

Only vectors go there, never the text of a passage and nothing about people. If the place is another company's, Sherpa still asks a coordinator in Slack before it sends anything there.

The setup asks for the place right after the question on search by meaning. If you answered that one with "No, by words alone", there are no vectors and it doesn't ask.

## Chroma

**With Docker,** pick Chroma in the setup and press Enter at its address. `docker compose up -d` then starts it along with Sherpa, and its data stays in a volume of its own.

**Without Docker,** start it first, in a window of its own. This uses [uv](https://docs.astral.sh/uv/):

```bash
uvx --python 3.12 --from "chromadb==1.5.9" chroma run --path ~/chroma-data
```

Then, in another window, run `.venv/bin/sherpa setup`:

1. Pick `2` for Chroma.
2. Press Enter for the address, `http://localhost:8000`.
3. Press Enter for no key.

Keep Chroma running for as long as Sherpa does. This Chroma has no password, so leave it on `localhost`, where only the same computer reaches it.

For a Chroma somewhere else, type its address and key instead. Chroma's own cloud service closed in December 2026. The open source program is still free.

## Qdrant

Pick `3` in the setup and give it the address, like `http://localhost:6333` or the one from its cloud's page, and the key.

## Postgres

Without Docker, add one package first: `.venv/bin/pip install '.[postgres]'`.

Pick `4` in the setup and give it the whole address: `postgresql://name:password@host/database`. It doesn't show while you type, because the password is in it. Sherpa makes one table, whose name starts with `sherpa_`, and turns on the `vector` extension if it may.

## If Sherpa runs in Docker and the database doesn't

For Sherpa inside its container, `localhost` is the container. Write `host.docker.internal` for the computer itself, as in `http://host.docker.internal:6333`. On Linux the database also has to accept connections from Docker's network, not only from `localhost`.

## Moving to another place

Run the setup again, pick the other one and restart. The vectors are made again from the text, and until they're all there, words alone answer. The old place keeps its copy. To clean up, delete what starts with `sherpa_` in it.

## When something's wrong

- **Is it connected?** `sherpa check` puts a vector in, finds it and takes it out again.
- **The database is down.** Sherpa keeps answering, by words alone, and tries again every minute.
- **It was emptied or lost.** Nothing to restore. Sherpa makes the vectors again.
- **Does search work well here?** `sherpa eval --search` asks 54 questions about a made-up handbook, with your search model.

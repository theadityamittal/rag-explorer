# Looking after Sherpa

It mostly looks after itself: a backup every day, the website read again every week, and the database brought up to date by an update. These are for when you want to look.

In the `sherpa` folder:

| To | Run |
|---|---|
| see how it's doing, and what it has used | `docker compose exec sherpa sherpa status` |
| see its log | `docker compose logs -f` |
| see what it did for the last messages, without their text | `docker compose exec sherpa sherpa trace` |
| try every key, model and database once | `docker compose run --rm sherpa check` |
| change the AI, the database or a token | `docker compose run --rm setup`, then `docker compose up -d` |
| stop it | `docker compose stop` |

Without Docker, it's `.venv/bin/sherpa` and the same word, like `.venv/bin/sherpa status`.

## Updates

```bash
git pull
docker compose build
docker compose up -d
```

The database is brought up to date by itself, with a backup first. Without Docker: stop it, `git pull`, `.venv/bin/pip install '.[mcp]'`, and start it again. If you installed it with uv, that's `uv pip install --reinstall-package sherpa '.[mcp]'`.

## Backups

One is made every day inside Sherpa's own volume, and seven are kept. They're on the same computer, so copy them somewhere else now and then:

```bash
docker compose cp sherpa:/data/backups .
```

They hold names and what people were helped with. Keep them where only coordinators can get at them.

## Going back to a backup

```bash
docker compose stop sherpa
docker compose run --rm sherpa restore
```

This lists them. Run it again with a name at the end to go back to that one, then `docker compose up -d`. Today's database is kept beside it for a week, in case you want it back. People who had their data deleted in the meantime stay deleted.

## If the computer was off

Sherpa catches up on messages and new members when it's back, up to a week. Reminders that are late say so.

## Limits

50 messages a day from one person and 500 from everyone, so that a bill can't run away. Change them in `.env` with `MESSAGES_PER_PERSON_PER_DAY` and `MESSAGES_PER_DAY`, then start Sherpa again.

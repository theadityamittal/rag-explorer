CREATE TABLE IF NOT EXISTS settings (
    name TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

-- Everything to do goes through here, so nothing is lost and nothing runs twice
CREATE TABLE IF NOT EXISTS inbox (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    key TEXT NOT NULL UNIQUE,
    user_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    payload TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'waiting',  -- waiting, running, done, failed, stopped
    tries INTEGER NOT NULL DEFAULT 0,
    not_before TEXT NOT NULL,
    stop_requested INTEGER NOT NULL DEFAULT 0,
    reply TEXT,
    error TEXT,
    model_calls INTEGER NOT NULL DEFAULT 0,
    answered_by TEXT NOT NULL DEFAULT '',  -- which model
    tokens_in INTEGER NOT NULL DEFAULT 0,
    tokens_out INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT
);
CREATE INDEX IF NOT EXISTS inbox_open ON inbox (status, user_id, id);

CREATE TABLE IF NOT EXISTS actions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id INTEGER NOT NULL REFERENCES inbox (id) ON DELETE CASCADE,
    tool TEXT NOT NULL,
    arguments TEXT NOT NULL,
    changes INTEGER NOT NULL,
    state TEXT NOT NULL,  -- started, done
    result TEXT,
    created_at TEXT NOT NULL
);

-- Messages that must not be posted twice
CREATE TABLE IF NOT EXISTS posts (
    key TEXT PRIMARY KEY,
    state TEXT NOT NULL,  -- sending, sent
    channel_id TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS people (
    user_id TEXT PRIMARY KEY,
    name TEXT NOT NULL DEFAULT '',
    time_zone TEXT NOT NULL DEFAULT 'UTC',
    state TEXT NOT NULL DEFAULT 'existing',
    channel_id TEXT NOT NULL DEFAULT '',
    role TEXT NOT NULL DEFAULT '',
    language TEXT NOT NULL DEFAULT '',
    facts TEXT NOT NULL DEFAULT '[]',
    last_heard_at TEXT,
    check_ins INTEGER NOT NULL DEFAULT 0,
    checked_in_at TEXT,
    check_ins_off INTEGER NOT NULL DEFAULT 0,
    joined_at TEXT,
    finished_at TEXT
);

CREATE TABLE IF NOT EXISTS steps (
    user_id TEXT NOT NULL REFERENCES people (user_id) ON DELETE CASCADE,
    id INTEGER NOT NULL,
    title TEXT NOT NULL,
    state TEXT NOT NULL,
    note TEXT NOT NULL DEFAULT '',
    about TEXT NOT NULL DEFAULT 'general',
    PRIMARY KEY (user_id, id)
);

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    role TEXT NOT NULL,
    text TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS messages_by_person ON messages (user_id, id);

-- What was asked and answered in channels, so a thread can go on
CREATE TABLE IF NOT EXISTS thread_messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    channel_id TEXT NOT NULL,
    thread_ts TEXT NOT NULL,
    user_id TEXT NOT NULL,  -- who asked, on the answer too
    role TEXT NOT NULL,
    text TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS thread_messages_by_thread
    ON thread_messages (channel_id, thread_ts, id);

CREATE TABLE IF NOT EXISTS sources (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,  -- website, pdf, answer
    name TEXT NOT NULL,
    title TEXT NOT NULL,
    url TEXT NOT NULL DEFAULT '',
    read_at TEXT NOT NULL,
    UNIQUE (kind, name)
);
CREATE TABLE IF NOT EXISTS passages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id INTEGER NOT NULL REFERENCES sources (id) ON DELETE CASCADE,
    page INTEGER,
    text TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS passages_by_source ON passages (source_id);
CREATE VIRTUAL TABLE IF NOT EXISTS passages_index
    USING fts5 (title, text, tokenize = 'porter unicode61 remove_diacritics 2');

CREATE TABLE IF NOT EXISTS questions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id INTEGER NOT NULL,
    user_id TEXT NOT NULL,
    text TEXT NOT NULL,
    answer TEXT,
    answered_by TEXT,
    created_at TEXT NOT NULL,
    closed INTEGER NOT NULL DEFAULT 0,
    UNIQUE (job_id, text)
);

CREATE TABLE IF NOT EXISTS slots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    starts_at TEXT NOT NULL,
    minutes INTEGER NOT NULL,
    place TEXT NOT NULL,
    capacity INTEGER NOT NULL,
    cancelled INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS bookings (
    user_id TEXT PRIMARY KEY,
    slot_id INTEGER NOT NULL REFERENCES slots (id),
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS reminders (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    text TEXT NOT NULL,
    due_at TEXT NOT NULL,
    state TEXT NOT NULL DEFAULT 'set',  -- set, sent
    UNIQUE (user_id, text, due_at)
);

CREATE TABLE IF NOT EXISTS introductions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    channel_id TEXT NOT NULL,
    text TEXT NOT NULL,
    state TEXT NOT NULL DEFAULT 'draft',  -- draft, posting, posted, discarded
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS feedback (
    message_key TEXT NOT NULL,
    user_id TEXT NOT NULL,
    good INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (message_key, user_id)
);

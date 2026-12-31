-- Nothing said before this moment is read back from Slack: they started over, or had
-- their data deleted
ALTER TABLE people ADD COLUMN forget_before TEXT;

-- How a coordinator wants something handled, in their own words
CREATE TABLE playbooks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    use_when TEXT NOT NULL,
    text TEXT NOT NULL,
    origin TEXT NOT NULL  -- slack, folder
);
ALTER TABLE people ADD COLUMN playbook TEXT NOT NULL DEFAULT '';  -- the one in use
ALTER TABLE people ADD COLUMN playbook_left INTEGER NOT NULL DEFAULT 0;  -- messages

-- Which tools of which plugins a coordinator has looked at and switched on
CREATE TABLE plugin_tools (
    server TEXT NOT NULL,
    tool TEXT NOT NULL,
    pin TEXT NOT NULL,  -- of exactly what they looked at
    for_everyone INTEGER NOT NULL,  -- or for coordinators only
    only_looks INTEGER NOT NULL,  -- it changes nothing, so it needs no Yes
    is_on INTEGER NOT NULL,
    set_by TEXT NOT NULL,
    set_at TEXT NOT NULL,
    PRIMARY KEY (server, tool)
);

CREATE TABLE plugin_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    server TEXT NOT NULL,
    tool TEXT NOT NULL,
    pin TEXT NOT NULL,
    arguments TEXT NOT NULL,
    asked_in TEXT NOT NULL DEFAULT '',  -- the key of the message with the card
    -- drafted (its card isn't saved yet), waiting for a Yes, started, done, failed, unknown (it may have happened), dropped
    state TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX plugin_calls_by_person ON plugin_calls (user_id, state);

-- What was said goes as soon as it's answered. This is for what's there already
UPDATE inbox SET payload = '{}', reply = NULL
    WHERE status NOT IN ('waiting', 'running', 'held');

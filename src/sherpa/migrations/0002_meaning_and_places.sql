-- For search by meaning. The id is made from the text, so reading a page again
-- finds the vector it already has
ALTER TABLE passages ADD COLUMN vector_id TEXT NOT NULL DEFAULT '';
ALTER TABLE passages ADD COLUMN vector_in TEXT NOT NULL DEFAULT '';  -- which set has it
CREATE INDEX passages_by_vector ON passages (vector_id);

CREATE TABLE vectors (
    space TEXT NOT NULL,
    id TEXT NOT NULL,
    vector BLOB NOT NULL,
    PRIMARY KEY (space, id)
);

-- Where text may be sent is now a list of places, not a switch for the backup AI
INSERT INTO settings
    SELECT 'backup_was_allowed', 'true' FROM settings
    WHERE name = 'setup' AND json_extract(value, '$.backup_ai');
UPDATE settings SET value = json_remove(value, '$.backup_ai') WHERE name = 'setup';

-- Nothing said before this moment is read back from Slack: they started over, or had
-- their data deleted
ALTER TABLE people ADD COLUMN forget_before TEXT;

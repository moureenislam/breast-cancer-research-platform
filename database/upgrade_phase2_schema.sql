-- Run once on a database created before the three-model version. Existing records are kept.
ALTER TABLE predictions ADD COLUMN details JSON NULL AFTER explanation_key;

-- Run once on a database created before version 3. Existing records are kept; the website fills in
-- the outcome of older analyses when it starts.
ALTER TABLE studies
  ADD COLUMN scan_date DATE NULL AFTER sequence_metadata,
  ADD COLUMN breast_side VARCHAR(16) NULL AFTER scan_date;
ALTER TABLE predictions
  ADD COLUMN outcome VARCHAR(32) NULL AFTER predicted_class,
  ADD COLUMN review_label VARCHAR(32) NULL AFTER details,
  ADD COLUMN review_note TEXT NULL AFTER review_label,
  ADD COLUMN reviewed_by BIGINT UNSIGNED NULL AFTER review_note,
  ADD COLUMN reviewed_at TIMESTAMP NULL AFTER reviewed_by,
  ADD INDEX ix_predictions_outcome (outcome),
  ADD CONSTRAINT fk_predictions_reviewer FOREIGN KEY (reviewed_by) REFERENCES users(id) ON DELETE SET NULL;

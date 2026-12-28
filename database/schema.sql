CREATE DATABASE IF NOT EXISTS breast_cancer CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
USE breast_cancer;
CREATE TABLE IF NOT EXISTS users (
 id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY, full_name VARCHAR(160) NOT NULL,
 email VARCHAR(254) NOT NULL UNIQUE, password_hash VARCHAR(255) NOT NULL,
 role ENUM('admin','researcher') NOT NULL DEFAULT 'researcher', is_active BOOLEAN NOT NULL DEFAULT TRUE, token_version INT UNSIGNED NOT NULL DEFAULT 0,
 created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
 updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
 last_login TIMESTAMP NULL
) ENGINE=InnoDB;
CREATE TABLE IF NOT EXISTS patients (
 id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY, patient_code VARCHAR(64) NOT NULL UNIQUE,
 display_name VARCHAR(160) NOT NULL, birth_date DATE NULL, sex VARCHAR(32) NULL, notes TEXT NULL,
 created_by BIGINT UNSIGNED NOT NULL, created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
 updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
 CONSTRAINT fk_patients_creator FOREIGN KEY (created_by) REFERENCES users(id), INDEX ix_patients_created_at(created_at), INDEX ix_patient_owner_created(created_by,created_at)
) ENGINE=InnoDB;
CREATE TABLE IF NOT EXISTS studies (
 id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY, patient_id BIGINT UNSIGNED NOT NULL,
 uploaded_by BIGINT UNSIGNED NOT NULL, modality VARCHAR(32) NOT NULL, original_filename VARCHAR(255) NOT NULL,
 storage_key VARCHAR(255) NOT NULL UNIQUE, mime_type VARCHAR(100) NOT NULL, byte_size BIGINT UNSIGNED NOT NULL,
 sha256 CHAR(64) NOT NULL, validation_status VARCHAR(32) NOT NULL DEFAULT 'not_verified',
 sequence_metadata JSON NULL, scan_date DATE NULL, breast_side VARCHAR(16) NULL, created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
 CONSTRAINT fk_studies_patient FOREIGN KEY(patient_id) REFERENCES patients(id) ON DELETE CASCADE,
 CONSTRAINT fk_studies_user FOREIGN KEY(uploaded_by) REFERENCES users(id), INDEX ix_studies_patient_created(patient_id,created_at)
) ENGINE=InnoDB;
CREATE TABLE IF NOT EXISTS predictions (
 id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY, study_id BIGINT UNSIGNED NOT NULL,
 created_by BIGINT UNSIGNED NOT NULL, model_name VARCHAR(160) NOT NULL, model_version VARCHAR(80) NOT NULL,
 predicted_class VARCHAR(80) NOT NULL, outcome VARCHAR(32) NULL, probabilities JSON NOT NULL, processing_ms INT UNSIGNED NOT NULL,
 explanation_key VARCHAR(255) NULL, details JSON NULL,
 review_label VARCHAR(32) NULL, review_note TEXT NULL, reviewed_by BIGINT UNSIGNED NULL, reviewed_at TIMESTAMP NULL, created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
 CONSTRAINT fk_predictions_study FOREIGN KEY(study_id) REFERENCES studies(id) ON DELETE CASCADE,
 CONSTRAINT fk_predictions_user FOREIGN KEY(created_by) REFERENCES users(id),
 CONSTRAINT fk_predictions_reviewer FOREIGN KEY(reviewed_by) REFERENCES users(id) ON DELETE SET NULL, INDEX ix_predictions_outcome(outcome), INDEX ix_predictions_created_at(created_at), INDEX ix_predictions_study(study_id)
) ENGINE=InnoDB;
CREATE TABLE IF NOT EXISTS reports (
 id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY, prediction_id BIGINT UNSIGNED NOT NULL,
 patient_id BIGINT UNSIGNED NOT NULL, created_by BIGINT UNSIGNED NOT NULL, storage_key VARCHAR(255) NOT NULL UNIQUE,
 created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
 CONSTRAINT fk_reports_prediction FOREIGN KEY(prediction_id) REFERENCES predictions(id) ON DELETE CASCADE,
 CONSTRAINT fk_reports_patient FOREIGN KEY(patient_id) REFERENCES patients(id) ON DELETE CASCADE,
 CONSTRAINT fk_reports_user FOREIGN KEY(created_by) REFERENCES users(id), INDEX ix_reports_patient(patient_id)
) ENGINE=InnoDB;
CREATE TABLE IF NOT EXISTS audit_logs (
 id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY, user_id BIGINT UNSIGNED NULL, action VARCHAR(100) NOT NULL,
 resource_type VARCHAR(80) NOT NULL, resource_id VARCHAR(80) NULL, created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
 CONSTRAINT fk_audit_user FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE SET NULL, INDEX ix_audit_created(created_at)
) ENGINE=InnoDB;
CREATE TABLE IF NOT EXISTS revoked_tokens (
 jti VARCHAR(64) NOT NULL PRIMARY KEY, expires_at TIMESTAMP NOT NULL, INDEX ix_revoked_expires(expires_at)
) ENGINE=InnoDB;



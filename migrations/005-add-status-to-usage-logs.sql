ALTER TABLE default.llm_usage_logs
  ADD COLUMN status ENUM('ok', 'error') NOT NULL DEFAULT 'ok' AFTER type,
  ADD KEY idx_status_created_at (status, created_at);

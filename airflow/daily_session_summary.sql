-- Filled by the Airflow DAG daily_session_summary. Safe to run more than once.
CREATE TABLE IF NOT EXISTS daily_session_summary (
  day              DATE PRIMARY KEY,
  sessions         INT NOT NULL,
  buyers           INT NOT NULL,
  conversion_rate  DOUBLE PRECISION NOT NULL,
  avg_score        DOUBLE PRECISION NOT NULL,
  cart_sessions    INT
);


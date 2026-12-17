"""
Daily batch job on the PostgreSQL serving layer: one summary row per day in daily_session_summary.

    check_source  ->  load_summary  ->  check_result

Each run handles one UTC day. The streaming pipeline fills eval_log and metrics_daily; this DAG only
reads them.
"""
from datetime import datetime, timedelta

from airflow.providers.postgres.hooks.postgres import PostgresHook
from airflow.sdk import dag, task
from airflow.timetables.interval import CronDataIntervalTimetable

# One UTC day. %(day)s is filled with the date of the run, for example 2019-10-01.
# ::timestamp, not ::date: PostgreSQL reads a date in the server time zone first, which shifts the day.
ONE_DAY = """t_pred >= %(day)s::timestamp AT TIME ZONE 'UTC'
         AND t_pred < (%(day)s::timestamp + interval '1 day') AT TIME ZONE 'UTC'"""


def count_sessions(day):
    hook = PostgresHook(postgres_conn_id="kappa_db")
    return hook.get_first(f"SELECT count(*) FROM eval_log WHERE {ONE_DAY}", parameters={"day": day})[0]


@dag(
    schedule=CronDataIntervalTimetable("0 0 * * *", timezone="UTC"),   # daily, after the day has ended
    start_date=datetime(2019, 10, 1),
    end_date=datetime(2020, 4, 30),
    catchup=False,          # old days are run on purpose with a backfill
    max_active_runs=1,
    default_args={"retries": 2, "retry_delay": timedelta(minutes=1)},
    tags=["kappa"],
)
def daily_session_summary():

    @task
    def check_source(ds):
        """Stop the run if the day has no sessions."""
        n = count_sessions(ds)
        if n == 0:
            raise ValueError(f"No sessions in eval_log for {ds}")
        print(f"{ds}: {n:,} sessions found")

    
    @task
    def load_summary(ds):
        """Replace the summary row of the day. Both statements run in one transaction."""
        PostgresHook(postgres_conn_id="kappa_db").run(
            [
                "DELETE FROM daily_session_summary WHERE day = %(day)s",
                f"""INSERT INTO daily_session_summary (day, sessions, buyers, conversion_rate, avg_score, cart_sessions)
                    SELECT %(day)s::date, count(*), sum(y), avg(y), avg(prob), count(*) FILTER (WHERE f_c >= 1)
                    FROM eval_log WHERE {ONE_DAY}""",
            ],
            parameters={"day": ds},
        )

        

    @task
    def check_result(ds):
        """Compare with metrics_daily, which the streaming pipeline counted on its own."""
        hook = PostgresHook(postgres_conn_id="kappa_db")
        day = {"day": ds}
        summary = hook.get_first("SELECT sessions FROM daily_session_summary WHERE day = %(day)s", parameters=day)
        expected = hook.get_first("SELECT n FROM metrics_daily WHERE day = %(day)s", parameters=day)
        if summary is None or summary != expected:
            raise ValueError(f"{ds}: summary has {summary}, metrics_daily has {expected}")
        print(f"{ds}: summary matches metrics_daily ({summary[0]:,} sessions)")

    check_source() >> load_summary() >> check_result()


daily_session_summary()

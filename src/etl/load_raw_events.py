import io
import os
from pathlib import Path

import pandas as pd
import psycopg2
from dotenv import load_dotenv

load_dotenv()

CSV_PATH = Path("data/raw/floodit_events.csv")
INIT_SQL_PATH = Path("sql/01_init_raw.sql")
CHUNK_SIZE = 50_000

TARGET_COLS = [
    "event_date",
    "event_ts",
    "first_touch_ts",
    "event_name",
    "user_pseudo_id",
    "country",
    "os",
    "device_category",
    "engagement_time_msec",
    "event_value",
    "board",
]


def get_connection():
    return psycopg2.connect(
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=os.getenv("POSTGRES_PORT", "5432"),
        dbname=os.getenv("POSTGRES_DB"),
        user=os.getenv("POSTGRES_USER"),
        password=os.getenv("POSTGRES_PASSWORD"),
    )


def transform_chunk(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop(columns=["screen_name"], errors="ignore").copy()
    df["event_date"] = pd.to_datetime(df["event_date"].astype(str), format="%Y%m%d").dt.date
    df["event_ts"] = pd.to_datetime(df["event_timestamp"], unit="us", utc=True)
    df["first_touch_ts"] = pd.to_datetime(df["user_first_touch_timestamp"], unit="us", utc=True)
    df["country"] = df["country"].fillna("UNKNOWN")
    df["os"] = df["os"].fillna("UNKNOWN")
    df["device_category"] = df["device_category"].fillna("UNKNOWN")
    df["engagement_time_msec"] = pd.to_numeric(df["engagement_time_msec"], errors="coerce").astype("Int64")
    df["event_value"] = pd.to_numeric(df["event_value"], errors="coerce")
    return df[TARGET_COLS]


def main():
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(INIT_SQL_PATH.read_text(encoding="utf-8"))
            cur.execute("DROP INDEX IF EXISTS raw.idx_raw_events_user_ts;")
            cur.execute("TRUNCATE TABLE raw.game_events;")
        conn.commit()

        total_rows = 0
        copy_sql = f"COPY raw.game_events ({', '.join(TARGET_COLS)}) FROM STDIN WITH (FORMAT CSV, NULL '')"

        for i, chunk in enumerate(pd.read_csv(CSV_PATH, chunksize=CHUNK_SIZE), start=1):
            clean_chunk = transform_chunk(chunk)
            buffer = io.StringIO()
            clean_chunk.to_csv(buffer, index=False, header=False, na_rep="")
            buffer.seek(0)

            with conn.cursor() as cur:
                cur.copy_expert(copy_sql, buffer)
            conn.commit()

            total_rows += len(clean_chunk)
            print(f"Chunk {i} yüklendi (Toplam: {total_rows:,} satır)")

        print("İndeks oluşturuluyor...")
        with conn.cursor() as cur:
            cur.execute(
                "CREATE INDEX idx_raw_events_user_ts ON raw.game_events (user_pseudo_id, event_ts);"
            )
        conn.commit()
        print(f"Tamamlandı. Toplam {total_rows:,} satır raw.game_events tablosuna yazıldı.")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
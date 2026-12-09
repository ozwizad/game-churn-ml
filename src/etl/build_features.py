import os
from pathlib import Path

import psycopg2
from dotenv import load_dotenv

load_dotenv()

SQL_PATH = Path("sql/02_build_features.sql")


def main():
    conn = psycopg2.connect(
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=os.getenv("POSTGRES_PORT", "5432"),
        dbname=os.getenv("POSTGRES_DB"),
        user=os.getenv("POSTGRES_USER"),
        password=os.getenv("POSTGRES_PASSWORD"),
    )
    try:
        with conn.cursor() as cur:
            cur.execute(SQL_PATH.read_text(encoding="utf-8"))
        conn.commit()
        print("features.user_d3_signals tablosu oluşturuldu.")
    finally:
        conn.close()


if __name__ == "__main__":
    main()

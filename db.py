import os
import psycopg
from psycopg.rows import dict_row
from dotenv import load_dotenv

load_dotenv()

def get_connection():
    return psycopg.connect(
        host=os.getenv("DB_HOST"),
        port=os.getenv("DB_PORT", "5432"),
        dbname=os.getenv("DB_NAME"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        row_factory=dict_row,
    )


def fetch_all(query, params=None):
    with get_connection() as conn:
        return conn.execute(query, params).fetchall()


def fetch_one(query, params=None):
    with get_connection() as conn:
        return conn.execute(query, params).fetchone()


def execute(query, params=None):
    with get_connection() as conn:
        conn.execute(query, params)


if __name__ == "__main__":
    print(fetch_one("SELECT version()")["version"])

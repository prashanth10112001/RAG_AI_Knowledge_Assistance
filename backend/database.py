import os
from pathlib import Path

import psycopg
import numpy as np

from dotenv import load_dotenv
from pgvector.psycopg import register_vector


ROOT_DIR = Path(__file__).resolve().parent.parent

load_dotenv(ROOT_DIR / ".env")

DB_HOST = "127.0.0.1"
DB_PORT = 5432
DB_NAME = "rag_db"
DB_USER = "rag_user"
DB_PASSWORD = os.getenv("POSTGRES_PASSWORD")


def get_connection():

    if not DB_PASSWORD:
        raise RuntimeError("POSTGRES_PASSWORD is missing")

    connection = psycopg.connect(
        host=DB_HOST,
        port=DB_PORT,
        dbname=DB_NAME,
        user=DB_USER,
        password=DB_PASSWORD,
        connect_timeout=5,
    )

    try:
        register_vector(connection)

    except Exception:
        connection.close()
        raise

    return connection


def test_connection():

    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("""
                SELECT
                    current_database(),
                    current_user;
            """)

            database, user = cursor.fetchone()

            print("Database connection successful")
            print("Database:", database)
            print("User:", user)

            cursor.execute("""
                SELECT extversion
                FROM pg_extension
                WHERE extname = 'vector';
            """)

            version = cursor.fetchone()[0]

            print("pgvector version:", version)

            test_vector = np.array([1.0, 2.0, 3.0], dtype=np.float32)

            cursor.execute("SELECT %s::vector;", (test_vector,))

            returned_vector = cursor.fetchone()[0]

            print("Original vector:", test_vector)
            print("Returned vector:", returned_vector)
            print("Returned type:", type(returned_vector))

            # assert np.allclose(test_vector, returned_vector), "Vector round-trip failed"
            returned_array = (
                returned_vector.to_numpy()
                if hasattr(returned_vector, "to_numpy")
                else np.asarray(returned_vector, dtype=np.float32)
            )

            assert np.allclose(test_vector, returned_array), "Vector round-trip failed"

            print("Vector round-trip: PASSED")


def initialize_database():

    schema_path = Path(__file__).resolve().parent / "schema.sql"

    schema = schema_path.read_text(encoding="utf-8")

    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(schema)

    print("Database schema initialized successfully")


if __name__ == "__main__":
    test_connection()

    initialize_database()

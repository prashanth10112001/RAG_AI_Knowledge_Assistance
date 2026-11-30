import sys
import time

from pathlib import Path
from statistics import mean

import numpy as np

from sqlalchemy import text


ROOT_DIR = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(ROOT_DIR / "backend"))


from app.core.config import settings

from app.db.session import engine, SessionLocal

from legacy.database import get_connection


def test_connection():

    print("\n1. Database connection")

    with engine.connect() as connection:
        row = connection.execute(
            text("""
                SELECT
                    current_database(),
                    current_user;
            """)
        ).one()

        print("Database:", row[0])
        print("User:", row[1])

        assert row[0] == settings.db_name
        assert row[1] == settings.db_user

        version = connection.execute(
            text("""
                SELECT extversion
                FROM pg_extension
                WHERE extname = 'vector';
            """)
        ).scalar_one()

        print("pgvector version:", version)

    print("Database connection: PASSED")


def test_vector_round_trip():

    print("\n2. Vector round-trip")

    original = np.array([1.0, 2.0, 3.0], dtype=np.float32)

    with engine.connect() as connection:
        returned = connection.exec_driver_sql(
            "SELECT %s::vector;", (original,)
        ).scalar_one()

    returned_array = (
        returned.to_numpy()
        if hasattr(returned, "to_numpy")
        else np.asarray(returned, dtype=np.float32)
    )

    print("Original:", original)

    print("Returned:", returned)

    assert np.allclose(original, returned_array)

    print("Vector round-trip: PASSED")


def test_hnsw_configuration():

    print("\n3. HNSW configuration")

    with engine.connect() as connection:
        ef_search = connection.execute(text("SHOW hnsw.ef_search;")).scalar_one()

    print("ef_search:", ef_search)

    assert int(ef_search) == (settings.hnsw_ef_search)

    print("HNSW configuration: PASSED")


def test_existing_data():

    print("\n4. Existing database data")

    with engine.connect() as connection:
        document_count = connection.execute(
            text("SELECT COUNT(*) FROM documents;")
        ).scalar_one()

        chunk_count = connection.execute(
            text("SELECT COUNT(*) FROM chunks;")
        ).scalar_one()

    print("Documents:", document_count)
    print("Chunks:", chunk_count)

    assert document_count == 1
    assert chunk_count == 86

    print("Existing data: PASSED")


def test_connection_reuse():

    print("\n5. Connection pool reuse")

    backend_pids = []

    for index in range(5):
        with engine.connect() as connection:
            pid = connection.execute(text("SELECT pg_backend_pid();")).scalar_one()

            backend_pids.append(pid)

            print(f"Request {index + 1}: Backend PID = {pid}")

    print("Unique physical connections:", len(set(backend_pids)))

    assert len(set(backend_pids)) == 1

    assert engine.pool.checkedout() == 0

    print("Pool status:", engine.pool.status())

    print("Connection reuse: PASSED")


def test_session():

    print("\n6. SQLAlchemy session")

    with SessionLocal() as session:
        result = session.execute(text("SELECT 1;")).scalar_one()

        assert result == 1

    assert engine.pool.checkedout() == 0

    print("Session execution: PASSED")


def benchmark_connections(runs=20):

    print("\n7. Connection overhead benchmark")

    raw_latencies = []
    pooled_latencies = []

    # Warm up both approaches.

    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute("SELECT 1;")
            cursor.fetchone()

    with engine.connect() as connection:
        connection.execute(text("SELECT 1;")).scalar_one()

    def measure_raw():

        start = time.perf_counter()

        with get_connection() as connection:
            with connection.cursor() as cursor:
                cursor.execute("SELECT 1;")
                cursor.fetchone()

        return (time.perf_counter() - start) * 1000

    def measure_pooled():

        start = time.perf_counter()

        with engine.connect() as connection:
            connection.execute(text("SELECT 1;")).scalar_one()

        return (time.perf_counter() - start) * 1000

    for index in range(runs):
        # Alternate order to reduce timing bias.

        if index % 2 == 0:
            raw_latencies.append(measure_raw())

            pooled_latencies.append(measure_pooled())

        else:
            pooled_latencies.append(measure_pooled())

            raw_latencies.append(measure_raw())

    raw_average = mean(raw_latencies)

    pooled_average = mean(pooled_latencies)

    print("Iterations:", runs)

    print(f"Raw Psycopg average: {raw_average:.4f} ms")

    print(f"SQLAlchemy pooled average: {pooled_average:.4f} ms")

    print(f"Observed speedup: {raw_average / pooled_average:.2f}x")


if __name__ == "__main__":
    try:
        test_connection()

        test_vector_round_trip()

        test_hnsw_configuration()

        test_existing_data()

        test_connection_reuse()

        test_session()

        benchmark_connections()

        print("\n" + "=" * 60)

        print("ALL SQLALCHEMY TESTS PASSED")

    finally:
        engine.dispose()

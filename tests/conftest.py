"""Every test that asks for a `store` runs twice: in memory and, when a test database is set, in PostgreSQL."""
import os

import pytest

from app.store import MemoryStore, PostgresStore

TEST_DATABASE_URL = os.getenv("TEST_DATABASE_URL")  # never point this at real data: the tests empty it


@pytest.fixture(params=["memory", "postgres"])
def store(request):
    if request.param == "memory":
        return MemoryStore()
    if not TEST_DATABASE_URL:
        pytest.skip("TEST_DATABASE_URL is not set")
    import psycopg

    with psycopg.connect(TEST_DATABASE_URL) as db:
        db.execute("truncate zaytoona.chats, zaytoona.bookings, zaytoona.usage")
    return PostgresStore(TEST_DATABASE_URL)

"""hello-database: an application with a database of its own.

marigold.toml sets `database = true`, so the platform creates a database
for this application and passes its address as
MARIGOLD_APPLICATION_DATABASE_URL. The application creates its table as it
starts; the entries are still there the next time it does.
"""

import os

from contextlib import asynccontextmanager

import psycopg

from fastapi import FastAPI
from pydantic import BaseModel, Field

DATABASE_URL = os.environ["MARIGOLD_APPLICATION_DATABASE_URL"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    with psycopg.connect(DATABASE_URL) as connection:
        connection.execute(
            "CREATE TABLE IF NOT EXISTS entries ("
            " id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,"
            " author text NOT NULL,"
            " message text NOT NULL,"
            " written_at timestamptz NOT NULL DEFAULT now())"
        )
    yield


app = FastAPI(title="hello-database", lifespan=lifespan)


class Entry(BaseModel):
    author: str = Field(description="Who is writing.")
    message: str = Field(description="What to write in the guest book.")


@app.post("/entries", operation_id="write_entry", summary="Write an entry", status_code=201)
def write_entry(entry: Entry) -> dict:
    """Add one entry to the guest book."""
    with psycopg.connect(DATABASE_URL) as connection:
        (number,) = connection.execute(
            "INSERT INTO entries (author, message) VALUES (%s, %s) RETURNING id",
            (entry.author, entry.message),
        ).fetchone()
    return {"id": number}


@app.get("/entries", operation_id="read_entries", summary="Read the guest book")
def read_entries() -> list[Entry]:
    """Every entry in the guest book, oldest first."""
    with psycopg.connect(DATABASE_URL) as connection:
        rows = connection.execute("SELECT author, message FROM entries ORDER BY id").fetchall()
    return [Entry(author=author, message=message) for author, message in rows]

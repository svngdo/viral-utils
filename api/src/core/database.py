import sqlite3
from collections.abc import AsyncGenerator
from typing import Annotated

from fastapi import Depends
from sqlalchemy import event
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncConnection, create_async_engine

from src.core.config import get_settings

settings = get_settings()
engine = create_async_engine(settings.database_url)

if engine.dialect.name == "sqlite":

    @event.listens_for(engine.sync_engine, "connect")
    def _enable_sqlite_foreign_keys(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()


def is_unique_violation(exc: IntegrityError) -> bool:
    orig = exc.orig
    return (
        getattr(orig, "sqlite_errorcode", None) == sqlite3.SQLITE_CONSTRAINT_UNIQUE
        or getattr(orig, "sqlstate", None) == "23505"
        or getattr(orig, "pgcode", None) == "23505"
    )


def is_foreign_key_violation(exc: IntegrityError) -> bool:
    orig = exc.orig
    return (
        getattr(orig, "sqlite_errorcode", None) == sqlite3.SQLITE_CONSTRAINT_FOREIGNKEY
        or getattr(orig, "sqlstate", None) == "23503"
        or getattr(orig, "pgcode", None) == "23503"
    )


async def get_db() -> AsyncGenerator[AsyncConnection]:
    async with engine.begin() as conn:
        yield conn


DB = Annotated[AsyncConnection, Depends(get_db)]

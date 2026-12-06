from collections.abc import AsyncGenerator
from functools import lru_cache
from typing import Annotated

from fastapi import Depends
from sqlalchemy import event
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine, create_async_engine

from src.core.config import get_settings


def create_db_engine(url: str, dialect: str) -> AsyncEngine:
    db_engine = create_async_engine(url)

    if dialect == "sqlite":

        @event.listens_for(db_engine.sync_engine, "connect")
        def _configure_sqlite(dbapi_connection, _connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA busy_timeout=5000")
            cursor.close()

    return db_engine


@lru_cache
def get_engine() -> AsyncEngine:
    settings = get_settings()
    return create_db_engine(settings.async_database_url, settings.database_dialect)


async def dispose_engine() -> None:
    if get_engine.cache_info().currsize > 0:
        await get_engine().dispose()
        get_engine.cache_clear()


async def get_db() -> AsyncGenerator[AsyncConnection]:
    async with get_engine().begin() as conn:
        yield conn


async def get_db_read() -> AsyncGenerator[AsyncConnection]:
    async with get_engine().connect() as conn:
        yield conn


DB = Annotated[AsyncConnection, Depends(get_db)]
ReadDB = Annotated[AsyncConnection, Depends(get_db_read)]

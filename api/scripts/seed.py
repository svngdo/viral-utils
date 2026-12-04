import asyncio

from sqlalchemy import text

from scripts.seed_data import SYSTEMS
from src.core.database import engine
from src.systems.repository import create_system
from src.systems.schemas import SystemRequest


async def seed_db():
    try:
        async with engine.begin() as db:
            for item in SYSTEMS:
                existing = await db.scalar(
                    text("SELECT id FROM systems WHERE name = :name"),
                    {"name": item["name"]},
                )
                if existing is None:
                    await create_system(db, SystemRequest(**item))
    finally:
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(seed_db())

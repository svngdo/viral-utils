import sqlite3
from pathlib import Path

from alembic import command
from tests.conftest import make_alembic_cfg

EXPECTED_INDEXES = {
    "ix_sources_system_id",
    "ix_videos_source_id",
    "ix_systems_updated_at",
    "ix_sources_updated_at",
    "ix_videos_status",
}


def _list_indexes(db_path: Path) -> set[str]:
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'index'"
        ).fetchall()
    return {row[0] for row in rows}


def test_database_indexes_migration_upgrade_and_downgrade(db_path: Path):
    cfg = make_alembic_cfg()
    command.upgrade(cfg, "head")

    assert EXPECTED_INDEXES.issubset(_list_indexes(db_path))

    command.downgrade(cfg, "069e111cfd1c")
    assert EXPECTED_INDEXES.isdisjoint(_list_indexes(db_path))

    command.upgrade(cfg, "head")
    assert EXPECTED_INDEXES.issubset(_list_indexes(db_path))

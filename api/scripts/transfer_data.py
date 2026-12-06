import argparse
import sqlite3
import uuid
from datetime import UTC, datetime
from pathlib import Path

from src.utils.text import normalize_text

DEFAULT_OLD_DB = Path("~/Desktop/viral-utils/v0.db").expanduser()
DEFAULT_NEW_DB = Path("~/Desktop/viral-utils/v1.db").expanduser()


def unix_to_iso(timestamp: int | None) -> str | None:
    if timestamp is None:
        return None
    return datetime.fromtimestamp(timestamp, tz=UTC).isoformat()


def transfer_systems(old_db: Path, new_db: Path) -> None:
    old_conn = sqlite3.connect(old_db)
    new_conn = sqlite3.connect(new_db)

    try:
        old_conn.row_factory = sqlite3.Row
        rows = old_conn.execute("""
            SELECT
                name,
                description,
                created_at,
                updated_at
            FROM systems
        """).fetchall()

        items = []
        for row in rows:
            system_id = str(uuid.uuid4())
            description = row["description"]
            items.append(
                {
                    **dict(row),
                    "id": system_id,
                    "name_sort": normalize_text(row["name"]),
                    "description_sort": normalize_text(description) or None,
                    "search_text": normalize_text(system_id, row["name"], description),
                    "created_at": unix_to_iso(row["created_at"]),
                    "updated_at": unix_to_iso(row["updated_at"]),
                }
            )

        new_conn.executemany(
            """
            INSERT INTO systems (
                id,
                name,
                name_sort,
                description,
                description_sort,
                search_text,
                created_at,
                updated_at
            )
            VALUES (
                :id,
                :name,
                :name_sort,
                :description,
                :description_sort,
                :search_text,
                :created_at,
                :updated_at
            )
            """,
            items,
        )

        new_conn.commit()
        print(f"Transferred {len(items)} systems.")
    except Exception:
        new_conn.rollback()
        raise
    finally:
        old_conn.close()
        new_conn.close()


def _get_sec_uid_to_system_name(old_db: Path) -> dict[str, str | None]:
    db = sqlite3.connect(old_db)
    try:
        db.row_factory = sqlite3.Row
        rows = db.execute("""
            SELECT u.sec_uid, s.name AS system_name
            FROM users u
            LEFT JOIN systems s ON u.system_id = s.id
        """)
        return {row["sec_uid"]: row["system_name"] for row in rows}
    finally:
        db.close()


def _get_system_name_to_id(new_db: Path) -> dict[str, str]:
    db = sqlite3.connect(new_db)
    try:
        db.row_factory = sqlite3.Row
        rows = db.execute("SELECT id, name FROM systems").fetchall()
        return {row["name"]: row["id"] for row in rows}
    finally:
        db.close()


def transfer_sources(old_db: Path, new_db: Path) -> None:
    old_conn = sqlite3.connect(old_db)
    new_conn = sqlite3.connect(new_db)

    sec_uid_to_system_name = _get_sec_uid_to_system_name(old_db)
    system_name_to_id = _get_system_name_to_id(new_db)

    try:
        old_conn.row_factory = sqlite3.Row
        rows = old_conn.execute("""
            SELECT
                sec_uid,
                name,
                translated_name,
                status,
                topic,
                niche,
                note,
                last_fetched,
                system_id,
                created_at,
                updated_at
            FROM users
        """).fetchall()

        items = []
        for row in rows:
            if row["name"] is None:
                continue

            source_id = str(uuid.uuid4())
            system_name = sec_uid_to_system_name.get(row["sec_uid"])
            system_id = system_name_to_id[system_name] if system_name else None
            url = f"https://douyin.com/user/{row['sec_uid']}"

            items.append(
                {
                    "id": source_id,
                    "system_id": system_id,
                    "platform": "douyin",
                    "external_id": row["sec_uid"],
                    "name_original": row["name"],
                    "name_translated": row["translated_name"],
                    "url": url,
                    "topic": row["topic"],
                    "niche": row["niche"],
                    "note": row["note"],
                    "search_text": normalize_text(
                        source_id,
                        "douyin",
                        row["sec_uid"],
                        row["name"],
                        row["translated_name"],
                        url,
                        row["topic"],
                        row["niche"],
                        row["note"],
                    ),
                    "last_fetched": unix_to_iso(row["last_fetched"]),
                    "created_at": unix_to_iso(row["created_at"]),
                    "updated_at": unix_to_iso(row["updated_at"]),
                }
            )

        new_conn.executemany(
            """
            INSERT INTO sources (
                id,
                system_id,
                platform,
                external_id,
                name_original,
                name_translated,
                url,
                topic,
                niche,
                note,
                search_text,
                last_fetched,
                created_at,
                updated_at
            )
            VALUES (
                :id,
                :system_id,
                :platform,
                :external_id,
                :name_original,
                :name_translated,
                :url,
                :topic,
                :niche,
                :note,
                :search_text,
                :last_fetched,
                :created_at,
                :updated_at
            )
            """,
            items,
        )

        new_conn.commit()
        print(f"Transferred {len(items)} sources.")
    except Exception:
        new_conn.rollback()
        raise
    finally:
        old_conn.close()
        new_conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Transfer v0 SQLite DB to v1 schema")
    parser.add_argument("--old-db", type=Path, default=DEFAULT_OLD_DB)
    parser.add_argument("--new-db", type=Path, default=DEFAULT_NEW_DB)
    args = parser.parse_args()

    old_db = args.old_db.expanduser()
    new_db = args.new_db.expanduser()

    transfer_systems(old_db, new_db)
    transfer_sources(old_db, new_db)


if __name__ == "__main__":
    main()

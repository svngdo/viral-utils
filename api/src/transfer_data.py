import sqlite3
import unicodedata
import uuid
from datetime import UTC, datetime


def normalize_text(values: list[str | None]) -> str:
    raw_text = " ".join(filter(None, [value for value in values]))

    # Return an empty searchable value for None or empty input.
    if not raw_text:
        return ""

    # Convert the text to a Unicode-aware lowercase form, then decompose
    # accented characters into a base character and combining accent marks.
    # Example: "Ệ" -> "ệ" -> "e" + combining marks.
    normalized = unicodedata.normalize("NFD", raw_text.casefold())

    # Remove combining accent marks (Unicode category "Mn").
    # Replace Vietnamese "đ" separately because NFD does not decompose it.
    # Example: "chuyện đường" -> "chuyen duong".
    without_accents = "".join(
        character for character in normalized if unicodedata.category(character) != "Mn"
    ).replace("đ", "d")

    # Keep letters and numbers, replacing punctuation, symbols, and existing
    # whitespace with spaces so adjacent words do not become joined.
    # Example: "api-server_v2!" -> "api server v2 ".
    alphanumeric_text = "".join(
        character if character.isalnum() else " " for character in without_accents
    )

    # Remove leading and trailing whitespace and collapse consecutive spaces,
    # tabs, and newlines into one regular space.
    # Example: "  chuyen   nha\nnho " -> "chuyen nha nho".
    return " ".join(alphanumeric_text.split())


OLD_DB = "/Users/sang/Desktop/viral-utils/v0.db"
NEW_DB = "/Users/sang/Desktop/viral-utils/v1.db"


def unix_to_iso(timestamp: int):
    return datetime.fromtimestamp(timestamp, tz=UTC).isoformat()


def transfer_systems():
    old_conn = sqlite3.connect(OLD_DB)
    new_conn = sqlite3.connect(NEW_DB)

    try:
        old_conn.row_factory = sqlite3.Row

        cursor = old_conn.cursor()

        rows = cursor.execute("""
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
                    "name_sort": normalize_text([row["name"]]),
                    "description_sort": (
                        normalize_text([description]) if description else None
                    ),
                    "search_text": normalize_text(
                        [system_id, row["name"], description]
                    ),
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

        print(f"Transferred {len(rows)} systems.")

    except Exception:
        new_conn.rollback()
        raise
    finally:
        old_conn.close()
        new_conn.close()


def get_source_name_to_system_name() -> dict[str, str | None]:
    db = sqlite3.connect(OLD_DB)

    try:
        db.row_factory = sqlite3.Row
        cursor = db.cursor()
        rows = cursor.execute("""
            SELECT u.name as source_name, s.name as system_name
            FROM users u
            LEFT JOIN systems s ON u.system_id = s.id
        """)
        return {row["source_name"]: row["system_name"] for row in rows}
    finally:
        db.close()


def get_system_name_to_id() -> dict[str, str]:
    db = sqlite3.connect(NEW_DB)

    try:
        db.row_factory = sqlite3.Row
        cursor = db.cursor()
        rows = cursor.execute("SELECT id, name FROM systems").fetchall()
        return {row["name"]: row["id"] for row in rows}
    finally:
        db.close()


def get_system_id(
    source_name_to_system_name: dict[str, str | None],
    system_name_to_id: dict[str, str],
    source_name: str,
):
    system_name = source_name_to_system_name[source_name]
    if system_name is None:
        return None
    print(f"{source_name} - {system_name} - {system_name_to_id[system_name]}")
    return system_name_to_id[system_name]


def transfer_sources():
    old_conn = sqlite3.connect(OLD_DB)
    new_conn = sqlite3.connect(NEW_DB)

    source_name_to_system_name = get_source_name_to_system_name()
    system_name_to_id = get_system_name_to_id()

    try:
        old_conn.row_factory = sqlite3.Row

        cursor = old_conn.cursor()

        rows = cursor.execute("""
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
            [
                {
                    **dict(row),
                    "id": str(uuid.uuid4()),
                    "system_id": get_system_id(
                        source_name_to_system_name,
                        system_name_to_id,
                        row["name"],
                    ),
                    "platform": "douyin",
                    "external_id": row["sec_uid"],
                    "name_original": row["name"],
                    "name_translated": row["translated_name"],
                    "url": "https://douyin.com/user/" + row["sec_uid"],
                    "search_text": normalize_text(
                        [
                            f"{uuid.uuid4()!s}",
                            source_name_to_system_name[row["name"]],
                            "douyin",
                            row["sec_uid"],
                            row["name"],
                            row["translated_name"],
                            f"https://douyin.com/user/{row['sec_uid']}",
                            row["topic"],
                            row["niche"],
                            row["note"],
                        ]
                    ),
                    "last_fetched": unix_to_iso(row["last_fetched"]),
                    "created_at": unix_to_iso(row["created_at"]),
                    "updated_at": unix_to_iso(row["updated_at"]),
                }
                for row in rows
                if row["name"] is not None
            ],
        )

        new_conn.commit()

        print(f"Transferred {len(rows)} sources.")

    except Exception:
        new_conn.rollback()
        raise
    finally:
        old_conn.close()
        new_conn.close()


def transfer_videos():
    pass


if __name__ == "__main__":
    transfer_systems()
    transfer_sources()
    transfer_videos()

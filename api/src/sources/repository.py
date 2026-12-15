from datetime import UTC, datetime
from uuid import UUID, uuid4

from sqlalchemy import bindparam, text
from sqlalchemy.ext.asyncio import AsyncConnection

from src.core.schemas import ColumnSort
from src.core.sorting import build_order_by
from src.core.text import normalize_text
from src.sources.schemas import Source, SourceRequest

_SOURCE_INSERT_COLUMNS = """
    id,
    system_id,
    platform,
    external_id,
    name_original,
    name_translated,
    topic,
    niche,
    note,
    search_text,
    last_fetched,
    created_at,
    updated_at
"""

_SOURCE_RETURNING_COLUMNS = """
    id,
    system_id,
    platform,
    external_id,
    name_original,
    name_translated,
    topic,
    niche,
    note,
    last_fetched,
    created_at,
    updated_at
"""

_SOURCE_SELECT_COLUMNS = """
    sources.id,
    sources.system_id,
    systems.name AS system_name,
    sources.platform,
    sources.external_id,
    sources.name_original,
    sources.name_translated,
    sources.topic,
    sources.niche,
    sources.note,
    sources.last_fetched,
    sources.created_at,
    sources.updated_at
"""

SORT_COLUMNS: dict[str, str] = {
    "system_name": "systems.name_sort",
    "platform": "sources.platform",
    "external_id": "sources.external_id",
    "name_original": "sources.name_original",
    "name_translated": "sources.name_translated",
    "topic": "sources.topic",
    "niche": "sources.niche",
    "note": "sources.note",
    "last_fetched": "sources.last_fetched",
    "created_at": "sources.created_at",
    "updated_at": "sources.updated_at",
}


def _build_source_search_text(
    source_id: str,
    data: SourceRequest,
) -> str:
    return normalize_text(
        [
            source_id,
            data.platform,
            data.external_id,
            data.name_original,
            data.name_translated,
            data.topic,
            data.niche,
            data.note,
        ]
    )


async def list_sources(
    db: AsyncConnection,
    search: str,
    sorting: list[ColumnSort],
    limit: int,
    offset: int,
) -> tuple[list[Source], int]:
    order_by = build_order_by(sorting, SORT_COLUMNS, "sources.updated_at DESC")

    search_text = normalize_text([search])
    conditions: list[str] = []
    params: dict[str, object] = {"limit": limit, "offset": offset}

    if search_text:
        conditions.append(
            "(sources.search_text LIKE :search OR systems.name_sort LIKE :search)"
        )
        params["search"] = f"%{search_text}%"

    where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""

    result = await db.execute(
        text(f"""
            SELECT
                {_SOURCE_SELECT_COLUMNS},
                COUNT(*) OVER() AS total_items
            FROM sources
            LEFT JOIN systems ON sources.system_id = systems.id
            {where_clause}
            ORDER BY {order_by}, sources.id ASC
            LIMIT :limit
            OFFSET :offset
        """),
        params,
    )

    rows = [dict(row) for row in result.mappings().all()]

    if rows:
        total_items = rows[0]["total_items"]
        for row in rows:
            row.pop("total_items")
    elif offset > 0:
        total_items = await get_source_count(db, search)
    else:
        total_items = 0

    return [Source.model_validate(row) for row in rows], total_items


async def create_source(
    db: AsyncConnection,
    data: SourceRequest,
    *,
    system_name: str | None = None,
) -> Source:
    source_id = str(uuid4())
    search_text = _build_source_search_text(source_id, data)
    now = datetime.now(UTC).isoformat()

    result = await db.execute(
        text(f"""
            INSERT INTO sources (
                {_SOURCE_INSERT_COLUMNS}
            )
            VALUES (
                :id,
                :system_id,
                :platform,
                :external_id,
                :name_original,
                :name_translated,
                :topic,
                :niche,
                :note,
                :search_text,
                :last_fetched,
                :created_at,
                :updated_at
            )
            RETURNING {_SOURCE_RETURNING_COLUMNS}
        """),
        {
            "id": source_id,
            "system_id": str(data.system_id) if data.system_id else None,
            "platform": data.platform,
            "external_id": data.external_id,
            "name_original": data.name_original,
            "name_translated": data.name_translated,
            "topic": data.topic,
            "niche": data.niche,
            "note": data.note,
            "search_text": search_text,
            "last_fetched": None,
            "created_at": now,
            "updated_at": now,
        },
    )

    row = dict(result.mappings().one())
    return Source.model_validate({**row, "system_name": system_name})


async def get_source_by_id(
    db: AsyncConnection,
    source_id: UUID,
) -> Source | None:
    result = await db.execute(
        text(f"""
            SELECT {_SOURCE_SELECT_COLUMNS}
            FROM sources
            LEFT JOIN systems ON sources.system_id = systems.id
            WHERE sources.id = :id
        """),
        {"id": str(source_id)},
    )

    row = result.mappings().one_or_none()
    return Source.model_validate(row) if row else None


async def get_source_count(db: AsyncConnection, search: str) -> int:
    search_text = normalize_text([search])
    if not search_text:
        result = await db.execute(text("SELECT COUNT(*) FROM sources"))
        return result.scalar_one()

    result = await db.execute(
        text("""
            SELECT COUNT(*)
            FROM sources
            LEFT JOIN systems ON sources.system_id = systems.id
            WHERE (sources.search_text LIKE :search OR systems.name_sort LIKE :search)
        """),
        {"search": f"%{search_text}%"},
    )

    return result.scalar_one()


async def update_source(
    db: AsyncConnection,
    source_id: UUID,
    data: SourceRequest,
    *,
    system_name: str | None = None,
) -> Source | None:
    source_id_str = str(source_id)
    search_text = _build_source_search_text(source_id_str, data)
    now = datetime.now(UTC).isoformat()

    result = await db.execute(
        text(f"""
            UPDATE sources
            SET
                system_id = :system_id,
                platform = :platform,
                external_id = :external_id,
                name_original = :name_original,
                name_translated = :name_translated,
                topic = :topic,
                niche = :niche,
                note = :note,
                search_text = :search_text,
                updated_at = :updated_at
            WHERE
                id = :id
            RETURNING {_SOURCE_RETURNING_COLUMNS}
        """),
        {
            "id": source_id_str,
            "system_id": str(data.system_id) if data.system_id else None,
            "platform": data.platform,
            "external_id": data.external_id,
            "name_original": data.name_original,
            "name_translated": data.name_translated,
            "topic": data.topic,
            "niche": data.niche,
            "note": data.note,
            "search_text": search_text,
            "updated_at": now,
        },
    )

    row = result.mappings().one_or_none()
    if row is None:
        return None

    return Source.model_validate({**row, "system_name": system_name})


async def delete_sources(
    db: AsyncConnection,
    source_ids: list[UUID],
) -> int:
    if not source_ids:
        return 0

    stmt = text("""
        DELETE FROM sources
        WHERE id IN :ids
    """).bindparams(bindparam("ids", expanding=True))

    result = await db.execute(stmt, {"ids": [str(i) for i in source_ids]})
    return result.rowcount

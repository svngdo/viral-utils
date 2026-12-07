from datetime import UTC, datetime
from uuid import UUID, uuid4

from sqlalchemy import bindparam, text
from sqlalchemy.ext.asyncio import AsyncConnection

from src.core.schemas import ColumnSort
from src.sources.schemas import Source, SourceRequest
from src.systems.exceptions import SystemNotFoundError
from src.systems.repository import get_system_by_id
from src.utils.text import normalize_text

_SOURCE_COLUMNS = """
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


async def _build_source_search_text(
    db: AsyncConnection,
    source_id: str,
    data: SourceRequest,
) -> tuple[str, str | None]:
    system = None
    if data.system_id is not None:
        system = await get_system_by_id(db, data.system_id)
        if system is None:
            raise SystemNotFoundError()

    system_name = system.name if system else None
    search_text = normalize_text(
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
    return search_text, system_name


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
    sources.search_text,
    sources.last_fetched,
    sources.created_at,
    sources.updated_at
"""

_SORT_COLUMN_MAP = {
    "system_name": "systems.name_sort",
}


async def list_sources(
    db: AsyncConnection,
    search: str,
    sorting: list[ColumnSort],
    limit: int,
    offset: int,
) -> list[Source]:
    search_text = normalize_text([search])
    if sorting:
        order_clauses = [
            f"{_SORT_COLUMN_MAP.get(order.id, f'sources.{order.id}')} {'DESC' if order.desc else 'ASC'} NULLS LAST"
            for order in sorting
        ]
    else:
        order_clauses = ["sources.updated_at DESC"]
    order_clauses.append("sources.id ASC")
    order_by = ", ".join(order_clauses)

    where_clause = (
        "WHERE (sources.search_text LIKE :search OR systems.name_sort LIKE :search)"
        if search_text
        else ""
    )

    result = await db.execute(
        text(f"""
            SELECT {_SOURCE_SELECT_COLUMNS}
            FROM sources
            LEFT JOIN systems ON sources.system_id = systems.id
            {where_clause}
            ORDER BY {order_by}
            LIMIT :limit
            OFFSET :offset
        """),
        {
            "search": f"%{search_text}%",
            "limit": limit,
            "offset": offset,
        },
    )

    rows = result.mappings().all()

    return [Source.model_validate(row) for row in rows]


async def create_source(
    db: AsyncConnection,
    data: SourceRequest,
) -> Source:
    source_id = str(uuid4())
    search_text, system_name = await _build_source_search_text(
        db, source_id, data
    )
    now = datetime.now(UTC).isoformat()

    result = await db.execute(
        text(f"""
            INSERT INTO sources (
                {_SOURCE_COLUMNS}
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
            RETURNING {_SOURCE_COLUMNS}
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
        {
            "id": str(source_id),
        },
    )

    row = result.mappings().one_or_none()

    return Source.model_validate(row) if row else None


async def get_source_count(db: AsyncConnection, search: str) -> int:
    search_text = normalize_text([search])
    if not search_text:
        result = await db.execute(text("SELECT COUNT(*) FROM sources"))
        return result.scalar_one()

    result = await db.execute(
        text(f"""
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
) -> Source | None:
    existing = await get_source_by_id(db, source_id)
    if existing is None:
        return None

    source_id_str = str(source_id)
    search_text, system_name = await _build_source_search_text(
        db, source_id_str, data
    )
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
            RETURNING {_SOURCE_COLUMNS}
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

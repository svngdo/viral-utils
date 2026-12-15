from datetime import UTC, datetime
from uuid import UUID, uuid4

from sqlalchemy import bindparam, text
from sqlalchemy.ext.asyncio import AsyncConnection

from src.core.schemas import ColumnSort
from src.core.text import normalize_text
from src.sources.schemas import Source, SourceRequest, SourceUpdateRequest
from src.systems.exceptions import SystemNotFoundError
from src.systems.repository import get_system_by_id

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


async def _resolve_system_name(
    db: AsyncConnection,
    system_id: UUID | None,
) -> str | None:
    if system_id is None:
        return None

    system = await get_system_by_id(db, system_id)
    if system is None:
        raise SystemNotFoundError()

    return system.name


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

SORTABLE_COLUMNS: frozenset[str] = frozenset(
    {
        "system_name",
        "platform",
        "external_id",
        "name_original",
        "name_translated",
        "topic",
        "niche",
        "note",
        "last_fetched",
        "created_at",
        "updated_at",
    }
)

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
    system_name = await _resolve_system_name(db, data.system_id)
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
    data: SourceUpdateRequest,
) -> Source | None:
    existing = await get_source_by_id(db, source_id)
    if existing is None:
        return None

    updates = data.model_dump(exclude_unset=True)
    merged = SourceRequest(
        system_id=updates.get("system_id", existing.system_id),
        platform=updates.get("platform", existing.platform),
        external_id=updates.get("external_id", existing.external_id),
        name_original=updates.get("name_original", existing.name_original),
        name_translated=updates.get("name_translated", existing.name_translated),
        topic=updates.get("topic", existing.topic),
        niche=updates.get("niche", existing.niche),
        note=updates.get("note", existing.note),
    )

    source_id_str = str(source_id)
    system_name = (
        await _resolve_system_name(db, merged.system_id)
        if "system_id" in updates
        else existing.system_name
    )
    search_text = _build_source_search_text(source_id_str, merged)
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
            "system_id": str(merged.system_id) if merged.system_id else None,
            "platform": merged.platform,
            "external_id": merged.external_id,
            "name_original": merged.name_original,
            "name_translated": merged.name_translated,
            "topic": merged.topic,
            "niche": merged.niche,
            "note": merged.note,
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

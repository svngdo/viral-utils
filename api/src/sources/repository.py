from datetime import UTC, datetime
from uuid import UUID, uuid4

from sqlalchemy import bindparam, text
from sqlalchemy.ext.asyncio import AsyncConnection

from src.core.schemas import ColumnSort
from src.core.sorting import build_order_by
from src.sources.schemas import Source, SourcePatchRequest, SourceRequest
from src.systems.exceptions import SystemNotFoundError
from src.systems.repository import get_system_by_id
from src.utils.text import normalize_text

_SOURCE_RETURN_COLUMNS = """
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
    sources.url,
    sources.topic,
    sources.niche,
    sources.note,
    sources.last_fetched,
    sources.created_at,
    sources.updated_at
"""

SORTABLE_COLUMNS: dict[str, str] = {
    "id": "sources.id",
    "systemId": "sources.system_id",
    "systemName": "systems.name_sort",
    "platform": "sources.platform",
    "externalId": "sources.external_id",
    "nameOriginal": "sources.name_original",
    "nameTranslated": "sources.name_translated",
    "url": "sources.url",
    "topic": "sources.topic",
    "niche": "sources.niche",
    "note": "sources.note",
    "lastFetched": "sources.last_fetched",
    "createdAt": "sources.created_at",
    "updatedAt": "sources.updated_at",
}


def _build_source_search_text(
    source_id: str,
    platform: str,
    external_id: str,
    name_original: str | None,
    name_translated: str | None,
    url: str | None,
    topic: str | None,
    niche: str | None,
    note: str | None,
) -> str:
    return normalize_text(
        source_id,
        platform,
        external_id,
        name_original,
        name_translated,
        url,
        topic,
        niche,
        note,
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


async def list_sources(
    db: AsyncConnection,
    search: str,
    sorting: list[ColumnSort],
    limit: int,
    offset: int,
) -> list[Source]:
    normalized_search = normalize_text(search)
    order_by = build_order_by(sorting, SORTABLE_COLUMNS, tie_breaker="sources.id ASC")

    where_clause = ""
    params: dict[str, object] = {
        "limit": limit,
        "offset": offset,
    }
    if normalized_search:
        where_clause = (
            "WHERE (sources.search_text LIKE :search OR systems.name_sort LIKE :search)"
        )
        params["search"] = f"%{normalized_search}%"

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
        params,
    )

    rows = result.mappings().all()

    return [Source.model_validate(row) for row in rows]


async def create_source(
    db: AsyncConnection,
    data: SourceRequest,
) -> Source:
    source_id = str(uuid4())
    system_name = await _resolve_system_name(db, data.system_id)
    search_text = _build_source_search_text(
        source_id=source_id,
        platform=data.platform,
        external_id=data.external_id,
        name_original=data.name_original,
        name_translated=data.name_translated,
        url=data.url,
        topic=data.topic,
        niche=data.niche,
        note=data.note,
    )
    now = datetime.now(UTC).isoformat()

    result = await db.execute(
        text(f"""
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
            RETURNING {_SOURCE_RETURN_COLUMNS}
        """),
        {
            "id": source_id,
            "system_id": str(data.system_id) if data.system_id else None,
            "platform": data.platform,
            "external_id": data.external_id,
            "name_original": data.name_original,
            "name_translated": data.name_translated,
            "url": data.url,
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
    normalized_search = normalize_text(search)
    if not normalized_search:
        result = await db.execute(text("SELECT COUNT(*) FROM sources"))
        return result.scalar_one()

    result = await db.execute(
        text("""
            SELECT COUNT(*)
            FROM sources
            LEFT JOIN systems ON sources.system_id = systems.id
            WHERE (sources.search_text LIKE :search OR systems.name_sort LIKE :search)
        """),
        {"search": f"%{normalized_search}%"},
    )

    return result.scalar_one()


async def update_source(
    db: AsyncConnection,
    source_id: UUID,
    data: SourcePatchRequest,
) -> Source | None:
    existing = await get_source_by_id(db, source_id)
    if existing is None:
        return None

    fields_set = data.model_fields_set
    system_id = data.system_id if "system_id" in fields_set else existing.system_id
    platform = (
        data.platform
        if "platform" in fields_set and data.platform is not None
        else existing.platform
    )
    external_id = (
        data.external_id
        if "external_id" in fields_set and data.external_id is not None
        else existing.external_id
    )
    name_original = (
        data.name_original if "name_original" in fields_set else existing.name_original
    )
    name_translated = (
        data.name_translated
        if "name_translated" in fields_set
        else existing.name_translated
    )
    url = data.url if "url" in fields_set else existing.url
    topic = data.topic if "topic" in fields_set else existing.topic
    niche = data.niche if "niche" in fields_set else existing.niche
    note = data.note if "note" in fields_set else existing.note

    system_name = await _resolve_system_name(db, system_id)
    source_id_str = str(source_id)
    search_text = _build_source_search_text(
        source_id=source_id_str,
        platform=platform,
        external_id=external_id,
        name_original=name_original,
        name_translated=name_translated,
        url=url,
        topic=topic,
        niche=niche,
        note=note,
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
                url = :url,
                topic = :topic,
                niche = :niche,
                note = :note,
                search_text = :search_text,
                updated_at = :updated_at
            WHERE
                id = :id
            RETURNING {_SOURCE_RETURN_COLUMNS}
        """),
        {
            "id": source_id_str,
            "system_id": str(system_id) if system_id else None,
            "platform": platform,
            "external_id": external_id,
            "name_original": name_original,
            "name_translated": name_translated,
            "url": url,
            "topic": topic,
            "niche": niche,
            "note": note,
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

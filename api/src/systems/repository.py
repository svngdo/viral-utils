from datetime import UTC, datetime
from uuid import UUID, uuid4

from sqlalchemy import bindparam, text
from sqlalchemy.ext.asyncio import AsyncConnection

from src.core.schemas import ColumnSort, SelectOption
from src.core.sorting import build_order_by
from src.systems.schemas import (
    System,
    SystemPatchRequest,
    SystemRequest,
)
from src.utils.text import normalize_text

_SYSTEM_SELECT_COLUMNS = """
    id,
    name,
    description,
    created_at,
    updated_at
"""

SORTABLE_COLUMNS: dict[str, str] = {
    "id": "id",
    "name": "name_sort",
    "description": "description_sort",
    "createdAt": "created_at",
    "updatedAt": "updated_at",
}


def _build_system_search_text(
    system_id: str,
    name: str,
    description: str | None,
) -> str:
    return normalize_text(system_id, name, description)


async def list_systems(
    db: AsyncConnection,
    search: str,
    sorting: list[ColumnSort],
    limit: int,
    offset: int,
) -> list[System]:
    normalized_search = normalize_text(search)
    order_by = build_order_by(sorting, SORTABLE_COLUMNS, tie_breaker="id ASC")

    where_clause = ""
    params: dict[str, object] = {
        "limit": limit,
        "offset": offset,
    }
    if normalized_search:
        where_clause = "WHERE search_text LIKE :search"
        params["search"] = f"%{normalized_search}%"

    result = await db.execute(
        text(f"""
            SELECT {_SYSTEM_SELECT_COLUMNS}
            FROM systems
            {where_clause}
            ORDER BY {order_by}
            LIMIT :limit
            OFFSET :offset
        """),
        params,
    )

    rows = result.mappings().all()

    return [System.model_validate(row) for row in rows]


async def list_system_options(db: AsyncConnection) -> list[SelectOption]:
    result = await db.execute(
        text("""
            SELECT id, name
            FROM systems
            ORDER BY name_sort ASC, id ASC
        """)
    )

    rows = result.mappings().all()
    return [SelectOption.model_validate(row) for row in rows]


async def create_system(
    db: AsyncConnection,
    data: SystemRequest,
) -> System:
    system_id = str(uuid4())
    name_sort = normalize_text(data.name)
    description_sort = normalize_text(data.description) or None
    search_text = _build_system_search_text(system_id, data.name, data.description)
    now = datetime.now(UTC).isoformat()

    result = await db.execute(
        text(f"""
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
            RETURNING {_SYSTEM_SELECT_COLUMNS}
        """),
        {
            "id": system_id,
            "name": data.name,
            "name_sort": name_sort,
            "description": data.description,
            "description_sort": description_sort,
            "search_text": search_text,
            "created_at": now,
            "updated_at": now,
        },
    )

    return System.model_validate(result.mappings().one())


async def get_system_by_id(
    db: AsyncConnection,
    system_id: UUID,
) -> System | None:
    result = await db.execute(
        text(f"""
            SELECT {_SYSTEM_SELECT_COLUMNS}
            FROM systems
            WHERE id = :id
        """),
        {
            "id": str(system_id),
        },
    )

    row = result.mappings().one_or_none()

    return System.model_validate(row) if row else None


async def get_system_count(db: AsyncConnection, search: str) -> int:
    normalized_search = normalize_text(search)
    if not normalized_search:
        result = await db.execute(text("SELECT COUNT(*) FROM systems"))
        return result.scalar_one()

    result = await db.execute(
        text("""
            SELECT COUNT(*)
            FROM systems
            WHERE search_text LIKE :search
        """),
        {"search": f"%{normalized_search}%"},
    )

    return result.scalar_one()


async def update_system(
    db: AsyncConnection,
    system_id: UUID,
    data: SystemPatchRequest,
) -> System | None:
    existing = await get_system_by_id(db, system_id)
    if existing is None:
        return None

    fields_set = data.model_fields_set
    name = (
        data.name if "name" in fields_set and data.name is not None else existing.name
    )
    description = (
        data.description if "description" in fields_set else existing.description
    )

    system_id_str = str(system_id)
    name_sort = normalize_text(name)
    description_sort = normalize_text(description) or None
    search_text = _build_system_search_text(system_id_str, name, description)

    result = await db.execute(
        text(f"""
            UPDATE systems
            SET
                name = :name,
                name_sort = :name_sort,
                description = :description,
                description_sort = :description_sort,
                search_text = :search_text,
                updated_at = :updated_at
            WHERE
                id = :id
            RETURNING {_SYSTEM_SELECT_COLUMNS}
        """),
        {
            "id": system_id_str,
            "name": name,
            "name_sort": name_sort,
            "description": description,
            "description_sort": description_sort,
            "search_text": search_text,
            "updated_at": datetime.now(UTC).isoformat(),
        },
    )

    row = result.mappings().one_or_none()

    return System.model_validate(row) if row else None


async def delete_systems(
    db: AsyncConnection,
    system_ids: list[UUID],
) -> int:
    if not system_ids:
        return 0

    stmt = text("""
        DELETE FROM systems
        WHERE id IN :ids
    """).bindparams(bindparam("ids", expanding=True))

    result = await db.execute(stmt, {"ids": [str(i) for i in system_ids]})

    return result.rowcount

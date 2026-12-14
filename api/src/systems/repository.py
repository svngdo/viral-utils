from datetime import UTC, datetime
from uuid import UUID, uuid4

from sqlalchemy import bindparam, text
from sqlalchemy.ext.asyncio import AsyncConnection

from src.core.schemas import ColumnSort, SelectOption
from src.core.text import normalize_text
from src.systems.schemas import (
    System,
    SystemRequest,
    SystemUpdateRequest,
)

SORTABLE_COLUMNS: frozenset[str] = frozenset(
    {
        "name",
        "description",
        "created_at",
        "updated_at",
    }
)

_SORT_COLUMN_MAP = {
    "name": "name_sort",
    "description": "description_sort",
}


def _build_system_search_text(
    system_id: str,
    data: SystemRequest,
) -> str:
    return normalize_text(
        [
            system_id,
            data.name,
            data.description,
        ]
    )


async def list_systems(
    db: AsyncConnection,
    search: str,
    sorting: list[ColumnSort],
    limit: int,
    offset: int,
) -> list[System]:
    if sorting:
        order_clauses = [
            f"{_SORT_COLUMN_MAP.get(order.id, order.id)} {'DESC' if order.desc else 'ASC'} NULLS LAST"
            for order in sorting
        ]
    else:
        order_clauses = ["updated_at DESC"]
    order_clauses.append("id ASC")
    order_by = ", ".join(order_clauses)

    search_text = normalize_text([search])
    where_clause = "WHERE search_text LIKE :search" if search_text else ""

    result = await db.execute(
        text(f"""
            SELECT
                id,
                name,
                description,
                created_at,
                updated_at
            FROM systems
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
    name_sort = normalize_text([data.name])
    description_sort = normalize_text([data.description]) if data.description else None
    search_text = _build_system_search_text(system_id, data)
    now = datetime.now(UTC).isoformat()

    result = await db.execute(
        text("""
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
            RETURNING
                id,
                name,
                description,
                created_at,
                updated_at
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
        text("""
            SELECT
                id,
                name,
                description,
                created_at,
                updated_at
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
    search_text = normalize_text([search])
    if not search_text:
        result = await db.execute(text("SELECT COUNT(*) FROM systems"))
        return result.scalar_one()

    result = await db.execute(
        text("""
            SELECT COUNT(*)
            FROM systems
            WHERE search_text LIKE :search
        """),
        {"search": f"%{search_text}%"},
    )

    return result.scalar_one()


async def update_system(
    db: AsyncConnection,
    system_id: UUID,
    data: SystemUpdateRequest,
) -> System | None:
    existing = await get_system_by_id(db, system_id)
    if existing is None:
        return None

    updates = data.model_dump(exclude_unset=True)
    merged = SystemRequest(
        name=updates.get("name", existing.name),
        description=updates.get("description", existing.description),
    )

    system_id_str = str(system_id)
    name_sort = normalize_text([merged.name])
    description_sort = (
        normalize_text([merged.description]) if merged.description else None
    )
    search_text = _build_system_search_text(system_id_str, merged)

    result = await db.execute(
        text("""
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
            RETURNING
                id,
                name,
                description,
                created_at,
                updated_at
        """),
        {
            "id": system_id_str,
            "name": merged.name,
            "name_sort": name_sort,
            "description": merged.description,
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

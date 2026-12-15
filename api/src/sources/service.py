from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncConnection

from src.core.schemas import ColumnSort
from src.sources import repository as sources_repo
from src.sources.schemas import Source, SourceRequest, SourceUpdateRequest
from src.systems import repository as systems_repo
from src.systems.exceptions import SystemNotFoundError


async def _resolve_system_name(
    db: AsyncConnection,
    system_id: UUID | None,
) -> str | None:
    if system_id is None:
        return None

    system = await systems_repo.get_system_by_id(db, system_id)
    if system is None:
        raise SystemNotFoundError()

    return system.name


async def list_sources(
    db: AsyncConnection,
    *,
    search: str,
    sorting: list[ColumnSort],
    limit: int,
    offset: int,
) -> tuple[list[Source], int]:
    return await sources_repo.list_sources(
        db,
        search=search,
        sorting=sorting,
        limit=limit,
        offset=offset,
    )


async def get_source_by_id(
    db: AsyncConnection,
    source_id: UUID,
) -> Source | None:
    return await sources_repo.get_source_by_id(db, source_id)


async def create_source(
    db: AsyncConnection,
    data: SourceRequest,
) -> Source:
    system_name = await _resolve_system_name(db, data.system_id)
    return await sources_repo.create_source(db, data, system_name=system_name)


async def update_source(
    db: AsyncConnection,
    source_id: UUID,
    data: SourceUpdateRequest,
) -> Source | None:
    existing = await sources_repo.get_source_by_id(db, source_id)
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

    system_name = (
        await _resolve_system_name(db, merged.system_id)
        if "system_id" in updates
        else existing.system_name
    )

    return await sources_repo.update_source(
        db,
        source_id,
        merged,
        system_name=system_name,
    )


async def delete_sources(
    db: AsyncConnection,
    source_ids: list[UUID],
) -> int:
    return await sources_repo.delete_sources(db, source_ids)

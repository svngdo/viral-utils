from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Query, Response, status
from sqlalchemy.exc import IntegrityError

from src.core.database import DB, ReadDB
from src.core.schemas import BulkDeleteRequest, Page, SelectOption
from src.core.sorting import parse_sorting
from src.systems import repository as systems_repo
from src.systems.exceptions import (
    NoSystemsFoundError,
    SystemNameExistsError,
    SystemNotFoundError,
)
from src.systems.schemas import (
    System,
    SystemPatchRequest,
    SystemRequest,
)

router = APIRouter(prefix="/systems")


def _is_unique_system_name_violation(exc: IntegrityError) -> bool:
    return "UNIQUE constraint failed: systems.name" in str(exc.orig)


@router.get("")
async def list_systems(
    db: ReadDB,
    *,
    search: str = "",
    sorting: str = "",
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> Page[System]:
    parsed_sorting = parse_sorting(sorting, systems_repo.SORTABLE_COLUMNS)
    systems = await systems_repo.list_systems(
        db,
        search=search,
        sorting=parsed_sorting,
        limit=limit,
        offset=offset,
    )
    system_count = await systems_repo.get_system_count(db, search=search)

    return Page(page_items=systems, total_items=system_count)


@router.get("/options")
async def list_system_options(db: ReadDB) -> list[SelectOption]:
    return await systems_repo.list_system_options(db)


@router.post("", status_code=status.HTTP_201_CREATED)
async def create_system(
    db: DB,
    *,
    request: SystemRequest,
) -> System:
    try:
        return await systems_repo.create_system(db, request)
    except IntegrityError as exc:
        if _is_unique_system_name_violation(exc):
            raise SystemNameExistsError() from None
        raise


@router.get("/{system_id}")
async def get_system(
    db: ReadDB,
    *,
    system_id: UUID,
) -> System:
    system = await systems_repo.get_system_by_id(db, system_id)
    if system is None:
        raise SystemNotFoundError()
    return system


@router.patch("/{system_id}")
async def update_system(
    db: DB,
    *,
    system_id: UUID,
    request: SystemPatchRequest,
) -> System:
    try:
        updated = await systems_repo.update_system(db, system_id, request)
    except IntegrityError as exc:
        if _is_unique_system_name_violation(exc):
            raise SystemNameExistsError() from None
        raise

    if updated is None:
        raise SystemNotFoundError()

    return updated


@router.delete("", status_code=status.HTTP_204_NO_CONTENT)
async def delete_systems(
    db: DB,
    *,
    body: BulkDeleteRequest,
) -> Response:
    deleted_count = await systems_repo.delete_systems(db, body.ids)

    if deleted_count == 0:
        raise NoSystemsFoundError()

    return Response(status_code=status.HTTP_204_NO_CONTENT)

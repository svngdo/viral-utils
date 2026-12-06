from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Query, Response, status
from sqlalchemy.exc import IntegrityError

from src.core.database import DB, ReadDB
from src.core.schemas import BulkDeleteRequest, Page
from src.core.sorting import parse_sorting
from src.sources import repository as sources_repo
from src.sources.exceptions import (
    NoSourcesFoundError,
    SourceExternalIdExistsError,
    SourceNotFoundError,
)
from src.sources.schemas import Source, SourcePatchRequest, SourceRequest

router = APIRouter(prefix="/sources")


def _is_unique_source_violation(exc: IntegrityError) -> bool:
    return "UNIQUE constraint failed: sources.platform, sources.external_id" in str(
        exc.orig
    )


@router.get("")
async def list_sources(
    db: ReadDB,
    *,
    search: str = "",
    sorting: str = "",
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> Page[Source]:
    parsed_sorting = parse_sorting(sorting, sources_repo.SORTABLE_COLUMNS)
    sources = await sources_repo.list_sources(
        db,
        search=search,
        sorting=parsed_sorting,
        limit=limit,
        offset=offset,
    )
    source_count = await sources_repo.get_source_count(db, search=search)

    return Page(page_items=sources, total_items=source_count)


@router.post("", status_code=status.HTTP_201_CREATED)
async def create_source(
    db: DB,
    *,
    request: SourceRequest,
) -> Source:
    try:
        return await sources_repo.create_source(db, request)
    except IntegrityError as exc:
        if _is_unique_source_violation(exc):
            raise SourceExternalIdExistsError() from None
        raise


@router.get("/{source_id}")
async def get_source(
    db: ReadDB,
    *,
    source_id: UUID,
) -> Source:
    source = await sources_repo.get_source_by_id(db, source_id)
    if source is None:
        raise SourceNotFoundError()
    return source


@router.patch("/{source_id}")
async def update_source(
    db: DB,
    *,
    source_id: UUID,
    request: SourcePatchRequest,
) -> Source:
    try:
        updated = await sources_repo.update_source(db, source_id, request)
    except IntegrityError as exc:
        if _is_unique_source_violation(exc):
            raise SourceExternalIdExistsError() from None
        raise

    if updated is None:
        raise SourceNotFoundError()

    return updated


@router.delete("", status_code=status.HTTP_204_NO_CONTENT)
async def delete_sources(
    db: DB,
    *,
    body: BulkDeleteRequest,
) -> Response:
    deleted_count = await sources_repo.delete_sources(db, body.ids)

    if deleted_count == 0:
        raise NoSourcesFoundError()

    return Response(status_code=status.HTTP_204_NO_CONTENT)

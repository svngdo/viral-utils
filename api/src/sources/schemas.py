from datetime import datetime
from enum import StrEnum

from pydantic import UUID4

from src.core.schemas import BaseSchema


class Platform(StrEnum):
    DOUYIN = "douyin"
    FACEBOOK = "facebook"
    YOUTUBE = "youtube"
    TIKTOK = "tiktok"


class Source(BaseSchema):
    id: UUID4
    system_id: UUID4 | None
    system_name: str | None = None
    platform: Platform
    external_id: str
    name_original: str | None
    name_translated: str | None
    url: str | None
    topic: str | None
    niche: str | None
    note: str | None
    search_text: str | None
    last_fetched: datetime | None
    created_at: datetime
    updated_at: datetime


class SourceRequest(BaseSchema):
    system_id: UUID4 | None = None
    platform: Platform
    external_id: str
    name_original: str | None = None
    name_translated: str | None = None
    url: str | None = None
    topic: str | None = None
    niche: str | None = None
    note: str | None = None

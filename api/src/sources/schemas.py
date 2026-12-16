from datetime import datetime
from enum import StrEnum
from typing import Annotated
from urllib.parse import quote

from pydantic import UUID4, StringConstraints, computed_field, field_validator

from src.core.schemas import BaseSchema

ExternalId = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=255),
]


class Platform(StrEnum):
    DOUYIN = "douyin"
    FACEBOOK = "facebook"
    YOUTUBE = "youtube"
    TIKTOK = "tiktok"


PLATFORM_URL_TEMPLATES = {
    Platform.DOUYIN: "https://douyin.com/user/{}",
    Platform.FACEBOOK: "https://facebook.com/{}",
    Platform.YOUTUBE: "https://youtube.com/channel/{}",
    Platform.TIKTOK: "https://tiktok.com/@{}",
}


class Source(BaseSchema):
    id: UUID4
    system_id: UUID4 | None
    system_name: str | None = None
    platform: Platform
    external_id: str
    name_original: str | None
    name_translated: str | None
    topic: str | None
    niche: str | None
    note: str | None
    last_fetched: datetime | None
    created_at: datetime
    updated_at: datetime

    @computed_field
    @property
    def url(self) -> str:
        return PLATFORM_URL_TEMPLATES[self.platform].format(
            quote(self.external_id, safe="")
        )


class SourceRequest(BaseSchema):
    system_id: UUID4 | None = None
    platform: Platform
    external_id: ExternalId
    name_original: str | None = None
    name_translated: str | None = None
    topic: str | None = None
    niche: str | None = None
    note: str | None = None


class SourceUpdateRequest(BaseSchema):
    system_id: UUID4 | None = None
    platform: Platform | None = None
    external_id: ExternalId | None = None
    name_original: str | None = None
    name_translated: str | None = None
    topic: str | None = None
    niche: str | None = None
    note: str | None = None

    @field_validator("platform", "external_id")
    @classmethod
    def reject_none(cls, value: object) -> object:
        if value is None:
            raise ValueError("This field cannot be null")
        return value

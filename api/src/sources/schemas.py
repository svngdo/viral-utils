from datetime import datetime
from enum import StrEnum
from typing import Annotated

from pydantic import UUID4, StringConstraints, model_validator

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
    last_fetched: datetime | None
    created_at: datetime
    updated_at: datetime


class SourceRequest(BaseSchema):
    system_id: UUID4 | None = None
    platform: Platform
    external_id: ExternalId
    name_original: str | None = None
    name_translated: str | None = None
    url: str | None = None
    topic: str | None = None
    niche: str | None = None
    note: str | None = None


class SourcePatchRequest(BaseSchema):
    system_id: UUID4 | None = None
    platform: Platform | None = None
    external_id: ExternalId | None = None
    name_original: str | None = None
    name_translated: str | None = None
    url: str | None = None
    topic: str | None = None
    niche: str | None = None
    note: str | None = None

    @model_validator(mode="after")
    def reject_null_required_fields(self) -> "SourcePatchRequest":
        if "platform" in self.model_fields_set and self.platform is None:
            raise ValueError("platform cannot be null")
        if "external_id" in self.model_fields_set and self.external_id is None:
            raise ValueError("externalId cannot be null")
        return self

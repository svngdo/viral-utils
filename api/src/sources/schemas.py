from datetime import datetime
from enum import StrEnum
from typing import Annotated, Self

from pydantic import UUID4, AfterValidator, StringConstraints, model_validator

from src.core.schemas import BaseSchema


def _validate_http_url(value: str) -> str:
    if not value.startswith(("http://", "https://")):
        raise ValueError("URL must start with http:// or https://")
    return value


ExternalId = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=255),
]
ShortText = Annotated[str, StringConstraints(max_length=255)]
LongText = Annotated[str, StringConstraints(max_length=2000)]
HttpUrlStr = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=2048),
    AfterValidator(_validate_http_url),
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
    name_original: ShortText | None = None
    name_translated: ShortText | None = None
    url: HttpUrlStr | None = None
    topic: ShortText | None = None
    niche: ShortText | None = None
    note: LongText | None = None


class SourcePatchRequest(BaseSchema):
    system_id: UUID4 | None = None
    platform: Platform | None = None
    external_id: ExternalId | None = None
    name_original: ShortText | None = None
    name_translated: ShortText | None = None
    url: HttpUrlStr | None = None
    topic: ShortText | None = None
    niche: ShortText | None = None
    note: LongText | None = None

    @model_validator(mode="after")
    def reject_null_required_fields(self) -> Self:
        if "platform" in self.model_fields_set and self.platform is None:
            raise ValueError("platform cannot be null")
        if "external_id" in self.model_fields_set and self.external_id is None:
            raise ValueError("externalId cannot be null")
        return self

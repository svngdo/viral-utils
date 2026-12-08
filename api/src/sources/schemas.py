from datetime import datetime
from enum import StrEnum

from pydantic import UUID4, computed_field

from src.core.schemas import BaseSchema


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
    search_text: str | None
    last_fetched: datetime | None
    created_at: datetime
    updated_at: datetime

    @computed_field
    @property
    def url(self) -> str:
        return PLATFORM_URL_TEMPLATES[self.platform].format(self.external_id)


class SourceRequest(BaseSchema):
    system_id: UUID4 | None = None
    platform: Platform
    external_id: str
    name_original: str | None = None
    name_translated: str | None = None
    topic: str | None = None
    niche: str | None = None
    note: str | None = None

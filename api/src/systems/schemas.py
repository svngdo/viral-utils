from datetime import datetime

from pydantic import UUID4

from src.schemas import BaseSchema
from src.types import SystemName


class System(BaseSchema):
    id: UUID4
    name: SystemName
    description: str | None
    search_text: str | None
    created_at: datetime
    updated_at: datetime


class SystemRequest(BaseSchema):
    name: SystemName
    description: str | None = None

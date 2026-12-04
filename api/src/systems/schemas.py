from datetime import datetime
from typing import Annotated

from pydantic import UUID4, StringConstraints

from src.core.schemas import BaseSchema

SystemName = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=2, max_length=255),
]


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

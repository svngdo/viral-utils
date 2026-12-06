from datetime import datetime
from typing import Annotated

from pydantic import UUID4, StringConstraints, model_validator

from src.core.schemas import BaseSchema

SystemName = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=2, max_length=255),
]


class System(BaseSchema):
    id: UUID4
    name: SystemName
    description: str | None
    created_at: datetime
    updated_at: datetime


class SystemRequest(BaseSchema):
    name: SystemName
    description: str | None = None


class SystemPatchRequest(BaseSchema):
    name: SystemName | None = None
    description: str | None = None

    @model_validator(mode="after")
    def reject_null_required_fields(self) -> "SystemPatchRequest":
        if "name" in self.model_fields_set and self.name is None:
            raise ValueError("name cannot be null")
        return self

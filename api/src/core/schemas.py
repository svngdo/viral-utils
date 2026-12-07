from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel


class BaseSchema(BaseModel):
    model_config = ConfigDict(
        # Extra keys raise a validation error
        extra="forbid",
        # JSON keys are camelCase: name_original <-> nameOriginal
        alias_generator=to_camel,
        # Python code can still use snake_case: Source(name_original="x")
        populate_by_name=True,  # also accept snake_case on input
        # Lets Pydantic read ORM objects: row.name_original
        from_attributes=True,  # build from ORM objects
    )


class Page[T](BaseSchema):
    page_items: list[T]
    total_items: int


class ColumnSort(BaseSchema):
    id: str
    desc: bool


class BulkDeleteRequest(BaseSchema):
    ids: list[UUID] = Field(min_length=1, max_length=500)


class SelectOption(BaseSchema):
    id: str
    name: str


class ErrorDetail(BaseSchema):
    code: str
    message: str
    fields: dict[str, str] | None = None


class ErrorResponse(BaseSchema):
    error: ErrorDetail

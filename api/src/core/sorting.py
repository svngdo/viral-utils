from collections.abc import Collection

from pydantic.alias_generators import to_camel

from src.core.exceptions import (
    InvalidSortingColumnError,
    InvalidSortingExpressionError,
)
from src.core.schemas import ColumnSort


def parse_sorting(
    sorting: str,
    allowed_columns: Collection[str],
) -> list[ColumnSort]:
    snake_by_camel = {to_camel(name): name for name in allowed_columns}

    result: list[ColumnSort] = []

    # skip empty parts (empty string, trailing comma)
    candidates = filter(None, (item.strip() for item in sorting.split(",")))

    for expression in candidates:
        column, *rest = expression.split()
        direction = rest[0].lower() if rest else "asc"

        if len(rest) > 1 or direction not in ("asc", "desc"):
            raise InvalidSortingExpressionError(expression=expression)

        if column not in snake_by_camel:
            raise InvalidSortingColumnError(column=column)

        result.append(ColumnSort(id=snake_by_camel[column], desc=direction == "desc"))

    return result

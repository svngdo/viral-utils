from collections.abc import Collection, Mapping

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


def build_order_by(
    sorting: list[ColumnSort],
    *,
    allowed_columns: Collection[str],
    default_order: str,
    tie_breaker: str,
    column_map: Mapping[str, str] | None = None,
    table_prefix: str = "",
) -> str:
    if sorting:
        clauses: list[str] = []
        for order in sorting:
            if order.id not in allowed_columns:
                raise InvalidSortingColumnError(column=order.id)
            sql_column = (
                column_map[order.id]
                if column_map and order.id in column_map
                else f"{table_prefix}{order.id}"
            )
            direction = "DESC" if order.desc else "ASC"
            clauses.append(f"{sql_column} {direction} NULLS LAST")
    else:
        clauses = [default_order]

    clauses.append(tie_breaker)
    return ", ".join(clauses)

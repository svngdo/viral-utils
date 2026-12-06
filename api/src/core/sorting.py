from collections.abc import Mapping

from src.core.exceptions import InvalidSortingColumn, InvalidSortingExpression
from src.core.schemas import ColumnSort


def parse_sorting(
    sorting: str,
    sortable_columns: Mapping[str, str],
) -> list[ColumnSort]:
    result: list[ColumnSort] = []
    seen: set[str] = set()

    # skip empty parts (empty string, trailing comma)
    candidates = filter(None, (item.strip() for item in sorting.split(",")))

    for expression in candidates:
        column, *rest = expression.split()
        direction = rest[0].lower() if rest else "asc"

        if len(rest) > 1 or direction not in ("asc", "desc"):
            raise InvalidSortingExpression(expression=expression)

        if column not in sortable_columns:
            raise InvalidSortingColumn(column=column)

        if column not in seen:
            seen.add(column)
            result.append(ColumnSort(id=column, desc=direction == "desc"))

    return result


def build_order_by(
    sorting: list[ColumnSort],
    sortable_columns: Mapping[str, str],
    tie_breaker: str = "id",
) -> str:
    order_clauses = [
        f"{sortable_columns[order.id]} {'DESC' if order.desc else 'ASC'} NULLS LAST"
        for order in sorting
    ]
    order_clauses.append(f"{tie_breaker} ASC")
    return ", ".join(order_clauses)

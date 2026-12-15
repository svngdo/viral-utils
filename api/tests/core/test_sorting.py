import pytest

from src.core.exceptions import (
    InvalidSortingColumnError,
    InvalidSortingExpressionError,
)
from src.core.schemas import ColumnSort
from src.core.sorting import build_order_by, parse_sorting

ALLOWED = frozenset({"name", "updated_at", "system_name"})


def test_parse_sorting_handles_empty_and_whitespace_and_trailing_commas():
    assert parse_sorting("", ALLOWED) == []
    assert parse_sorting("   , ,  ", ALLOWED) == []
    assert parse_sorting("name asc, ", ALLOWED) == [ColumnSort(id="name", desc=False)]


def test_parse_sorting_defaults_to_asc_and_handles_case_insensitive_direction():
    assert parse_sorting("name, updatedAt DESC, systemName AsC", ALLOWED) == [
        ColumnSort(id="name", desc=False),
        ColumnSort(id="updated_at", desc=True),
        ColumnSort(id="system_name", desc=False),
    ]


@pytest.mark.parametrize(
    "expression",
    [
        "name up",
        "name asc desc",
        "updatedAt descending",
    ],
)
def test_parse_sorting_rejects_invalid_expression(expression: str):
    with pytest.raises(InvalidSortingExpressionError):
        parse_sorting(expression, ALLOWED)


@pytest.mark.parametrize(
    "sorting",
    [
        "searchText asc",
        "unknown_col desc",
        "updated_at asc",
    ],
)
def test_parse_sorting_rejects_disallowed_column(sorting: str):
    with pytest.raises(InvalidSortingColumnError):
        parse_sorting(sorting, ALLOWED)


def test_build_order_by_uses_default_when_sorting_is_empty():
    assert (
        build_order_by(
            [],
            allowed_columns=ALLOWED,
            default_order="sources.updated_at DESC",
            tie_breaker="sources.id ASC",
            table_prefix="sources.",
        )
        == "sources.updated_at DESC, sources.id ASC"
    )


def test_build_order_by_maps_columns_and_prefixes_and_rejects_unknown():
    clause = build_order_by(
        [
            ColumnSort(id="system_name", desc=True),
            ColumnSort(id="updated_at", desc=False),
        ],
        allowed_columns=ALLOWED,
        default_order="sources.updated_at DESC",
        tie_breaker="sources.id ASC",
        column_map={"system_name": "systems.name_sort"},
        table_prefix="sources.",
    )
    assert clause == (
        "systems.name_sort DESC NULLS LAST, "
        "sources.updated_at ASC NULLS LAST, "
        "sources.id ASC"
    )

    with pytest.raises(InvalidSortingColumnError):
        build_order_by(
            [ColumnSort(id="search_text", desc=False)],
            allowed_columns=ALLOWED,
            default_order="updated_at DESC",
            tie_breaker="id ASC",
        )

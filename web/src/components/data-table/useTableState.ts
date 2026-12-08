import { useState } from "react";
import type {
  PaginationState,
  RowSelectionState,
  SortingState,
} from "@/components/data-table/types";
import { useDebounce } from "@/hooks/useDebounce";

export function useTableState({
  defaultPagination = {
    pageIndex: 0,
    pageSize: 10,
  },
  defaultSorting = [],
}: {
  defaultPagination?: PaginationState;
  defaultSorting?: SortingState;
} = {}) {
  // Pagination
  const [pagination, setPagination] = useState<PaginationState>(defaultPagination);

  // Sorting
  const [sorting, setSorting] = useState<SortingState>(defaultSorting);

  // Filtering
  const [search, setSearch] = useState("");
  const debouncedSearch = useDebounce<string>(search);

  // Row Selection
  const [rowSelection, setRowSelection] = useState<RowSelectionState>({});

  function reset() {
    setPagination(defaultPagination);
    setSorting(defaultSorting);
    setSearch("");
    setRowSelection({});
  }

  return {
    // Pagination
    pagination,
    setPagination,

    // Sorting
    sorting,
    setSorting,

    // Filter
    search,
    setSearch,
    debouncedSearch,

    // Row Selection
    rowSelection,
    setRowSelection,

    reset,
  };
}

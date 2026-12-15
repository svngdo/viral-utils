import { useEffect, useState } from "react";
import type {
  PaginationState,
  RowSelectionState,
  SortingState,
} from "@/components/data-table/types";

const SEARCH_DEBOUNCE_MS = 300;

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
  const [debouncedSearch, setDebouncedSearch] = useState("");

  // Row Selection
  const [rowSelection, setRowSelection] = useState<RowSelectionState>({});

  useEffect(() => {
    if (search === debouncedSearch) return;

    const timeout = setTimeout(() => {
      setDebouncedSearch(search);
      setPagination((prev) =>
        prev.pageIndex === 0 ? prev : { ...prev, pageIndex: 0 },
      );
      setRowSelection({});
    }, SEARCH_DEBOUNCE_MS);

    return () => clearTimeout(timeout);
  }, [search, debouncedSearch]);

  function reset() {
    setPagination(defaultPagination);
    setSorting(defaultSorting);
    setSearch("");
    setDebouncedSearch("");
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

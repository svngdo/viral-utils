import { useEffect } from "react";
import type {
  ColumnSort,
  PaginationState,
  TableState,
} from "@/components/data-table/types";
import { generatePageNumbers } from "@/components/data-table/utils";

export function useTable<TData, TMeta = unknown>({
  data,
  totalItems,
  getRowId,
  meta,

  // Pagination
  pagination,
  setPagination,

  // Sorting
  sorting,
  setSorting,

  // Search
  search,
  setSearch: setRawSearch,
  debouncedSearch,

  // Row Selection
  rowSelection,
  setRowSelection,
}: {
  data: TData[];
  totalItems: number;
  getRowId?: (row: TData, index: number) => string;
  meta?: TMeta;
} & TableState) {
  /**
   * Pagination
   */
  const totalPages = Math.ceil(totalItems / pagination.pageSize);
  const canPreviousPage = pagination.pageIndex > 0;
  const canNextPage = pagination.pageIndex < totalPages - 1;

  // Clamp pageIndex when totalPages shrinks (e.g., after deleting all rows on the last page)
  useEffect(() => {
    if (totalPages > 0 && pagination.pageIndex >= totalPages) {
      setPagination((prev) => ({
        ...prev,
        pageIndex: totalPages - 1,
      }));
    }
  }, [totalPages, pagination.pageIndex, setPagination]);

  function clearRowSelection() {
    setRowSelection({});
  }

  function setPageIndex(index: PaginationState["pageIndex"]) {
    if (!Number.isFinite(index)) return;

    const lastPageIndex = Math.max(0, totalPages - 1);
    const nextIndex = Math.max(0, Math.min(index, lastPageIndex));

    if (nextIndex === pagination.pageIndex) return;

    setPagination((prev) => ({
      ...prev,
      pageIndex: nextIndex,
    }));

    clearRowSelection();
  }

  function setPageSize(size: PaginationState["pageSize"]) {
    if (!Number.isInteger(size) || size <= 0) return;
    if (size === pagination.pageSize) return;

    setPagination({
      pageIndex: 0,
      pageSize: size,
    });

    clearRowSelection();
  }

  function previousPage() {
    const currentPageIndex = pagination.pageIndex;
    if (currentPageIndex <= 0) return;
    setPageIndex(currentPageIndex - 1);
  }

  function nextPage() {
    const currentPageIndex = pagination.pageIndex;
    if (currentPageIndex >= totalPages - 1) return;
    setPageIndex(currentPageIndex + 1);
  }

  /**
   * Sorting
   */
  function toggleSorting(sortId: ColumnSort["id"]) {
    setSorting((prev) => {
      const existing = prev.find((sort) => sort.id === sortId);

      // Unsorted -> Ascending
      if (!existing) {
        return [...prev, { id: sortId, desc: false }];
      }

      // Ascending -> Descending
      if (!existing.desc) {
        return prev.map((sort) =>
          sort.id === sortId ? { ...sort, desc: true } : sort,
        );
      }

      // Descending -> Unsorted
      return prev.filter((sort) => sort.id !== sortId);
    });

    setPagination((prev) => (prev.pageIndex === 0 ? prev : { ...prev, pageIndex: 0 }));
    clearRowSelection();
  }

  function clearSorting() {
    setSorting([]);
    setPagination((prev) => (prev.pageIndex === 0 ? prev : { ...prev, pageIndex: 0 }));
    clearRowSelection();
  }

  /**
   * Filtering
   */
  function setSearch(value: string) {
    setRawSearch(value);
    setPagination((prev) => (prev.pageIndex === 0 ? prev : { ...prev, pageIndex: 0 }));
    clearRowSelection();
  }

  /**
   * Row Selection
   */
  function resolveRowId(row: TData, index: number) {
    return getRowId ? getRowId(row, index) : String(index);
  }

  const pageRowIds = data.map(resolveRowId);
  const selectedIds = pageRowIds.filter((id) => rowSelection[id]);
  const isAllPageRowsSelected =
    pageRowIds.length > 0 && pageRowIds.every((id) => rowSelection[id]);
  const isSomePageRowsSelected =
    pageRowIds.some((id) => rowSelection[id]) && !isAllPageRowsSelected;

  function togglePageRowSelected(id: string) {
    if (!pageRowIds.includes(id)) return;

    setRowSelection((prev) => {
      const next = { ...prev };

      if (next[id]) {
        delete next[id];
      } else {
        next[id] = true;
      }

      return next;
    });
  }

  function toggleAllPageRowsSelected() {
    setRowSelection((prev) => {
      const allSelected = pageRowIds.length > 0 && pageRowIds.every((id) => prev[id]);
      if (allSelected) {
        return {};
      }
      return Object.fromEntries(pageRowIds.map((id) => [id, true]));
    });
  }

  return {
    data,
    totalItems,
    getRowId: resolveRowId,

    // Pagination
    pageIndex: pagination.pageIndex,
    pageSize: pagination.pageSize,
    totalPages,
    pageNumbers: generatePageNumbers(pagination.pageIndex, totalPages),
    canPreviousPage,
    canNextPage,
    setPageIndex,
    setPageSize,
    previousPage,
    nextPage,

    // Sorting
    sorting,
    toggleSorting,
    clearSorting,

    // Search
    search,
    setSearch,
    debouncedSearch,

    // Row Selection
    rowSelection,
    setRowSelection,
    clearRowSelection,
    selectedIds,
    pageRowIds,
    isAllPageRowsSelected,
    isSomePageRowsSelected,
    togglePageRowSelected,
    toggleAllPageRowsSelected,

    meta: meta as TMeta,
  };
}

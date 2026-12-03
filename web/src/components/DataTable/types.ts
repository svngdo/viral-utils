import type { ReactNode } from "react";
import type { useTable } from "@/components/DataTable/useTable";
import type { useTableState } from "@/components/DataTable/useTableState";

/**
 * State
 */
export type PaginationState = {
  pageIndex: number;
  pageSize: number;
};

export type ColumnSort = {
  id: string;
  desc: boolean;
};

export type SortingState = ColumnSort[];

export type RowSelectionState = Record<string, boolean>;

/**
 * Hook return types
 */
export type TableState = ReturnType<typeof useTableState>;

export type Table<TData, TMeta = unknown> = ReturnType<typeof useTable<TData, TMeta>>;

/**
 * Columns
 */
export type HeaderContext<TData, TMeta = unknown> = {
  table: Table<TData, TMeta>;
  column: ColumnDef<TData, TMeta>;
};

export type CellContext<TData, TMeta = unknown> = {
  table: Table<TData, TMeta>;
  row: TData;
  column: ColumnDef<TData, TMeta>;
};

export type ColumnDef<TData, TMeta = unknown> = {
  /** Unique column ID. Also used as the API sort key. */
  id: string;
  header?: ReactNode | ((ctx: HeaderContext<TData, TMeta>) => ReactNode);
  headerClassName?: string;
  cell?: (ctx: CellContext<TData, TMeta>) => ReactNode;
  cellClassName?: string;
  sortable?: boolean;
  interactive?: boolean;
};

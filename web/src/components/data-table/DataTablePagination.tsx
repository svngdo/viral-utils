import type { Table } from "@/components/data-table/types";
import { Button } from "@/components/ui/Button";

const PAGE_SIZES = [5, 10, 20, 30, 50];

export function DataTablePagination<TData, TMeta>({
  table,
  pageSizes = PAGE_SIZES,
  disabled = false,
}: {
  table: Table<TData, TMeta>;
  pageSizes?: number[];
  disabled?: boolean;
}) {
  const start = table.totalItems === 0 ? 0 : table.pageIndex * table.pageSize + 1;
  const end = Math.min((table.pageIndex + 1) * table.pageSize, table.totalItems);

  return (
    <div className="flex flex-wrap items-center justify-between gap-3 px-3">
      {/* Page size */}
      <div className="flex items-center gap-2 text-sm">
        <span className="text-sm text-gray-500">Rows per page</span>
        <select
          className="rounded border border-gray-400 px-3 py-2 text-sm"
          disabled={disabled}
          value={table.pageSize}
          onChange={(e) => table.setPageSize(Number(e.target.value))}
        >
          {pageSizes.map((size) => (
            <option key={size} value={size}>
              {size}
            </option>
          ))}
        </select>
      </div>

      {/* Pagination controls */}
      <div className="flex flex-wrap items-center gap-4 text-sm">
        <span className="tabular-nums">
          {start}-{end} of {table.totalItems}
        </span>

        <nav className="flex items-center gap-1">
          {table.canPreviousPage && (
            <Button disabled={disabled} onClick={table.previousPage}>
              &lt; Prev
            </Button>
          )}

          {table.pageNumbers.map((pageIndex) =>
            typeof pageIndex === "number" ? (
              <Button
                key={pageIndex}
                variant={table.pageIndex === pageIndex ? "secondary" : "outline"}
                onClick={() => table.setPageIndex(pageIndex)}
              >
                {pageIndex + 1}
              </Button>
            ) : (
              <span
                key={`ellipsis-${pageIndex}`}
                // key={`ellipsis-${pageIndex}-${table.pageNumbers.indexOf(pageIndex)}`}
              >
                ...
              </span>
            ),
          )}

          {table.canNextPage && (
            <Button disabled={disabled} onClick={table.nextPage}>
              Next &gt;
            </Button>
          )}
        </nav>
      </div>
    </div>
  );
}

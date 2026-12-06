import type { ReactNode, SyntheticEvent } from "react";
import { DataTableHeader } from "@/components/data-table/DataTableHeader";
import type { ColumnDef, Table } from "@/components/data-table/types";
import { Spinner } from "@/components/ui/Spinner";
import { cn } from "@/lib/cn";

export function DataTable<TData, TMeta = unknown>({
  table,
  columns,
  isLoading,
  loadingMessage,
  emptyMessage = "No results.",
  onRowDoubleClick,
}: {
  table: Table<TData, TMeta>;
  columns: ColumnDef<TData, TMeta>[];
  isLoading?: boolean;
  loadingMessage?: string;
  emptyMessage?: string;
  onRowDoubleClick?: (row: TData) => void;
}) {
  const rows = table.data;

  function stopPropagation(e: SyntheticEvent) {
    e.stopPropagation();
  }

  return (
    <div className="w-full overflow-x-auto">
      <table
        className={cn(
          "w-full table-auto border-collapse",
          "[&_:is(th)]:text-left",
          "[&_:is(td,th)]:truncate [&_:is(td,th)]:px-3 [&_:is(td,th)]:py-2",
        )}
      >
        <thead className="border-b border-gray-200">
          <tr>
            {columns.map((column) => (
              <DataTableHeader key={column.id} table={table} column={column} />
            ))}
          </tr>
        </thead>

        <tbody className="divide-y divide-gray-200">
          {isLoading ? (
            <FullRow colSpan={columns.length}>
              <Spinner label={loadingMessage} />
            </FullRow>
          ) : rows.length === 0 ? (
            <FullRow colSpan={columns.length}>{emptyMessage}</FullRow>
          ) : (
            rows.map((row, rowIndex) => (
              <tr
                key={table.getRowId(row, rowIndex)}
                className={cn(
                  "hover:bg-gray-50",
                  onRowDoubleClick && "cursor-pointer select-none",
                )}
                onDoubleClick={() => onRowDoubleClick?.(row)}
              >
                {columns.map((column) => (
                  <td
                    key={column.id}
                    className={cn(
                      column.className,
                      column.interactive && "cursor-default",
                    )}
                    onDoubleClick={column.interactive ? stopPropagation : undefined}
                  >
                    {typeof column.cell === "function"
                      ? column.cell({ table, row, rowIndex, column })
                      : column.cell}
                  </td>
                ))}
              </tr>
            ))
          )}
        </tbody>
      </table>
    </div>
  );
}

function FullRow({ colSpan, children }: { colSpan: number; children: ReactNode }) {
  return (
    <tr className="text-center">
      <td colSpan={colSpan}>{children}</td>
    </tr>
  );
}

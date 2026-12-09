import { DataTableHeader } from "@/components/data-table/DataTableHeader";
import type { ColumnDef, Table } from "@/components/data-table/types";
import { Spinner } from "@/components/ui/Spinner";

export function DataTable<TData, TMeta>({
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

  function stopPropagation(e: React.SyntheticEvent) {
    e.stopPropagation();
  }

  return (
    <div className="w-full overflow-x-auto">
      <table
        className={[
          "w-full table-auto border-collapse text-sm",
          "[&_th]:text-left [&_th]:text-xs [&_th]:font-medium [&_th]:text-gray-500",
          "[&_td]:px-3 [&_td]:py-2 [&_:is(td,th)]:truncate",
        ].join(" ")}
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
            rows.map((row, index) => (
              <tr
                key={table.getRowId(row, index)}
                className={[
                  "hover:bg-gray-50",
                  onRowDoubleClick && "cursor-pointer select-none",
                ].join(" ")}
                onDoubleClick={() => onRowDoubleClick?.(row)}
              >
                {columns.map((column) => (
                  <td
                    key={column.id}
                    className={[
                      column.className,
                      column.interactive && "cursor-default",
                    ].join(" ")}
                    onDoubleClick={column.interactive ? stopPropagation : undefined}
                  >
                    {typeof column.cell === "function"
                      ? column.cell({ table, row, column })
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

function FullRow({
  colSpan,
  children,
}: {
  colSpan: number;
  children: React.ReactNode;
}) {
  return (
    <tr className="text-center">
      <td colSpan={colSpan}>{children}</td>
    </tr>
  );
}

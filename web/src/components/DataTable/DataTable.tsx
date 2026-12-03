import { DataTableHeader } from "@/components/DataTable/DataTableHeader";
import type { ColumnDef, Table } from "@/components/DataTable/types";
import { Spinner } from "@/components/Spinner";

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
          "w-full table-fixed border-collapse",
          "[&_:is(th)]:text-left",
          "[&_:is(td,th)]:px-3 [&_:is(td,th)]:py-2 [&_:is(td,th)]:truncate",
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
                      column.cellClassName,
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
